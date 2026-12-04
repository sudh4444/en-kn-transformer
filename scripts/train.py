"""KN-13: training loop.   -> scripts/train.py

  # quick pipeline check on the K2200 (~40 min): small model, few updates
  python scripts/train.py --config configs/small.yaml --run-name smoke \
      --set train.max_steps=1500 train.grad_accum_steps=2 train.warmup_steps=300 --eval-every 250

  # longer run, resumable
  python scripts/train.py --config configs/small.yaml --run-name small --max-hours 10
  python scripts/train.py --config configs/small.yaml --run-name small --resume

Notes
  * Batches are token-budgeted (see data.py); one optimizer update = grad_accum_steps micro-batches.
  * Loss is divided by the number of real target tokens in the WHOLE update.
  * precision: fp32 (default; right for the Maxwell K2200). fp16 = autocast + GradScaler, only
    worth it on GPUs with fast fp16 (T4/V100/A100...): --set train.precision=fp16
  * Resume restarts at the beginning of the saved epoch (a little data repeats; harmless).
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path

import torch
from torch.utils.tensorboard import SummaryWriter

from kntrans.config import PAD_ID, Config
from kntrans.data import TokenBatchSampler, TokenizedPairs, make_loader
from kntrans.model import Transformer
from kntrans.train_utils import apply_overrides, load_checkpoint, lr_scale, save_checkpoint, smoothed_loss_sum
from kntrans.utils import set_seed


def groups(loader, n):
    """Yield lists of n micro-batches; an incomplete tail group at epoch end is dropped."""
    buf = []
    for b in loader:
        buf.append(b)
        if len(buf) == n:
            yield buf
            buf = []


@torch.no_grad()
def evaluate(model, loader, dev, vocab_size):
    model.eval()
    nll, n = 0.0, 0
    for b in loader:
        b = {k: v.to(dev, non_blocking=True) for k, v in b.items()}
        logits = model(b["src"], b["tgt_in"])
        nll += torch.nn.functional.cross_entropy(
            logits.float().reshape(-1, vocab_size), b["tgt_out"].reshape(-1),
            ignore_index=PAD_ID, reduction="sum").item()
        n += (b["tgt_out"] != PAD_ID).sum().item()
    model.train()
    return nll / n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/small.yaml")
    ap.add_argument("--set", nargs="*", default=[], help="overrides, e.g. train.max_steps=2000")
    ap.add_argument("--run-name", default="small")
    ap.add_argument("--train-cache", default="data/cache/train")
    ap.add_argument("--valid-cache", default="data/cache/valid")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--max-hours", type=float, default=0.0, help="stop (and save) after this wall-clock time")
    ap.add_argument("--log-every", type=int, default=50)
    ap.add_argument("--eval-every", type=int, default=1000)
    ap.add_argument("--num-workers", type=int, default=2)
    a = ap.parse_args()

    cfg = Config.from_yaml(a.config)
    apply_overrides(cfg, a.set)
    T, M = cfg.train, cfg.model
    set_seed(T.seed)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = T.precision == "fp16" and dev.type == "cuda"
    if T.precision not in ("fp32", "fp16"):
        raise SystemExit("train.precision must be fp32 or fp16 (bf16 is emulated/slow on Maxwell)")

    ckpt_dir = Path(T.ckpt_dir) / a.run_name; ckpt_dir.mkdir(parents=True, exist_ok=True)
    writer = SummaryWriter(str(Path(T.log_dir) / a.run_name))

    train_ds, valid_ds = TokenizedPairs(a.train_cache), TokenizedPairs(a.valid_cache)
    sampler = TokenBatchSampler(train_ds.src_lens, train_ds.tgt_lens, T.max_tokens_per_batch, shuffle=True, seed=T.seed)
    loader = make_loader(train_ds, sampler, a.num_workers)
    valid_loader = make_loader(valid_ds, TokenBatchSampler(valid_ds.src_lens, valid_ds.tgt_lens,
                               T.max_tokens_per_batch, shuffle=False), 0)

    model = Transformer(M).to(dev).train()
    opt_cls = torch.optim.AdamW if T.weight_decay > 0 else torch.optim.Adam
    kw = {"weight_decay": T.weight_decay} if T.weight_decay > 0 else {}
    opt = opt_cls(model.parameters(), lr=T.lr, betas=(0.9, 0.98), eps=1e-9, **kw)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: lr_scale(s, T.warmup_steps))
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    step, epoch, best = 0, 0, float("inf")
    last = ckpt_dir / "last.pt"
    if a.resume and last.exists():
        step, epoch, best = load_checkpoint(last, model, opt, sched, scaler, dev)
        print(f"resumed from {last}: step {step}, epoch {epoch}, best valid nll {best:.4f}")

    tokens_per_update = T.max_tokens_per_batch * T.grad_accum_steps
    print(f"device {dev} | precision {T.precision} | params {model.num_parameters() / 1e6:.1f}M | "
          f"train pairs {len(train_ds)} | ~{tokens_per_update} padded tokens/update | "
          f"~{len(sampler)} micro-batches/epoch")

    t0 = time.time(); win_t = time.time(); win_loss = 0.0; win_tok = 0; skipped = 0
    done = step >= T.max_steps

    def validate_and_save():
        nonlocal best
        nll = evaluate(model, valid_loader, dev, M.vocab_size)
        print(f"  [valid] step {step}  nll/token {nll:.4f}  ppl {2.718281828 ** nll:.2f}")
        writer.add_scalar("valid/nll", nll, step); writer.add_scalar("valid/ppl", 2.718281828 ** nll, step)
        if nll < best:
            best = nll
            save_checkpoint(ckpt_dir / "best.pt", model, opt, sched, scaler, step, epoch, best, cfg)
        save_checkpoint(last, model, opt, sched, scaler, step, epoch, best, cfg)

    while not done:
        sampler.set_epoch(epoch)
        for group in groups(loader, T.grad_accum_steps):
            n_tok = sum(int((b["tgt_out"] != PAD_ID).sum()) for b in group)
            loss_total = 0.0
            for b in group:
                b = {k: v.to(dev, non_blocking=True) for k, v in b.items()}
                with torch.autocast("cuda", dtype=torch.float16, enabled=use_amp):
                    logits = model(b["src"], b["tgt_in"])
                loss_sum = smoothed_loss_sum(logits.reshape(-1, M.vocab_size), b["tgt_out"].reshape(-1), T.label_smoothing)
                scaler.scale(loss_sum / n_tok).backward()
                loss_total += loss_sum.item()

            scaler.unscale_(opt)
            gn = torch.nn.utils.clip_grad_norm_(model.parameters(), T.grad_clip)
            if not use_amp and not torch.isfinite(gn):
                skipped += 1
                print(f"  non-finite grad norm at step {step}; skipping update (total skipped {skipped})")
                opt.zero_grad(set_to_none=True)
                continue
            scaler.step(opt); scaler.update(); sched.step()
            opt.zero_grad(set_to_none=True)
            step += 1
            win_loss += loss_total; win_tok += n_tok

            if step % a.log_every == 0:
                dt = time.time() - win_t
                lr = sched.get_last_lr()[0]
                mem = torch.cuda.max_memory_allocated() / 1024**2 if dev.type == "cuda" else 0
                print(f"step {step:6d} | ep {epoch} | loss {win_loss / win_tok:.4f} | lr {lr:.2e} | gn {float(gn):.2f} | "
                      f"{win_tok / dt:,.0f} tgt-tok/s | peak {mem:.0f}MB | {(time.time() - t0) / 60:.1f} min")
                writer.add_scalar("train/loss", win_loss / win_tok, step); writer.add_scalar("train/lr", lr, step)
                writer.add_scalar("train/grad_norm", float(gn), step)
                writer.add_scalar("train/tgt_tok_per_s", win_tok / dt, step)
                win_loss, win_tok, win_t = 0.0, 0, time.time()

            if step % a.eval_every == 0:
                validate_and_save()
            if step >= T.max_steps or (a.max_hours and (time.time() - t0) / 3600 >= a.max_hours):
                done = True
                break
        epoch += 1

    validate_and_save()
    writer.close()
    print(f"finished at step {step} (best valid nll {best:.4f}). checkpoints in {ckpt_dir}")


if __name__ == "__main__":
    main()
