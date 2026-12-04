"""KN-11: (1) can the model memorize 32 real sentences?  (2) does a worst-case batch fit in VRAM?
   -> scripts/overfit_test.py

  python scripts/overfit_test.py --config configs/small.yaml
Run this BEFORE any long training. If (1) fails there is a bug; if (2) fails, lower max_tokens_per_batch.
"""
import argparse
import time

import torch
import torch.nn.functional as F

from kntrans.config import BOS_ID, EOS_ID, PAD_ID, Config
from kntrans.data import TokenizedPairs, collate
from kntrans.model import Transformer
from kntrans.tokenizer import Tokenizer
from kntrans.utils import cuda_memory_report, set_seed


@torch.no_grad()
def greedy(model, src, max_len):
    memory, src_mask = model.encode(src)
    ys = torch.full((src.size(0), 1), BOS_ID, dtype=torch.long, device=src.device)
    for _ in range(max_len):
        nxt = model.decode(ys, memory, src_mask)[:, -1].argmax(-1, keepdim=True)
        ys = torch.cat([ys, nxt], dim=1)
        if (ys == EOS_ID).any(dim=1).all():
            break
    out = []
    for row in ys[:, 1:].tolist():
        out.append(row[: row.index(EOS_ID)] if EOS_ID in row else row)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/small.yaml")
    ap.add_argument("--cache", default="data/cache/train")
    ap.add_argument("--tokenizer", default="tokenizer/spm.model")
    ap.add_argument("--n", type=int, default=32)
    ap.add_argument("--steps", type=int, default=400)
    ap.add_argument("--lr", type=float, default=5e-4)
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args()

    set_seed(1234)
    cfg = Config.from_yaml(a.config)
    dev = torch.device(a.device if torch.cuda.is_available() else "cpu")
    print("device:", dev)

    # ---------------- (1) overfit n real sentences (dropout off)
    mcfg = Config.from_yaml(a.config).model
    mcfg.dropout = 0.0
    ds = TokenizedPairs(a.cache)
    batch = {k: v.to(dev) for k, v in collate([ds[i] for i in range(a.n)]).items()}
    model = Transformer(mcfg).to(dev)
    print(f"params: {model.num_parameters() / 1e6:.1f}M   batch: {tuple(batch['src'].shape)} -> {tuple(batch['tgt_out'].shape)}")
    opt = torch.optim.Adam(model.parameters(), lr=a.lr, betas=(0.9, 0.98), eps=1e-9)

    model.train()
    for step in range(1, a.steps + 1):
        logits = model(batch["src"], batch["tgt_in"])
        loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), batch["tgt_out"].reshape(-1), ignore_index=PAD_ID)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        gn = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        if step == 1 or step % 25 == 0:
            print(f"step {step:4d}  loss {loss.item():.4f}  grad_norm {gn:.2f}")

    model.eval()
    hyp = greedy(model, batch["src"], mcfg.max_len)
    ref = [[i for i in row if i not in (PAD_ID, EOS_ID)] for row in batch["tgt_out"].tolist()]
    exact = sum(h == r for h, r in zip(hyp, ref))
    tok = Tokenizer(a.tokenizer)
    print(f"\nexact-match after memorizing: {exact}/{a.n}")
    for i in range(2):
        print("  EN :", tok.decode(batch["src"][i].tolist()))
        print("  REF:", tok.decode(ref[i]))
        print("  HYP:", tok.decode(hyp[i]))
    ok = loss.item() < 0.1 and exact >= 0.9 * a.n
    print("\nKN-11 overfit check:", "PASS" if ok else "FAIL (loss should be < 0.1 and >= 90% exact match)")

    # ---------------- (2) worst-case memory probe with the real train config (dropout on)
    if dev.type == "cuda":
        del model, opt, logits, loss
        torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
        pm = cfg.model
        t_len = pm.max_len                                   # longest sentences the cache allows
        bsz = max(1, cfg.train.max_tokens_per_batch // t_len)
        model = Transformer(pm).to(dev).train()
        opt = torch.optim.Adam(model.parameters(), lr=1e-4)
        src = torch.randint(4, pm.vocab_size, (bsz, t_len), device=dev)
        tgt = torch.randint(4, pm.vocab_size, (bsz, t_len), device=dev)
        torch.cuda.synchronize(); t0 = time.time()
        for _ in range(3):
            logits = model(src, tgt)
            loss = F.cross_entropy(logits.reshape(-1, pm.vocab_size), tgt.reshape(-1))
            opt.zero_grad(set_to_none=True); loss.backward(); opt.step()
        torch.cuda.synchronize()
        print(f"\nmemory probe: batch {bsz} x {t_len} tokens ({bsz * t_len} tokens, fp32, dropout {pm.dropout})")
        print(cuda_memory_report("peak after 3 steps"))
        print(f"time/step: {(time.time() - t0) / 3 * 1000:.0f} ms   "
              f"-> {cfg.train.max_tokens_per_batch * cfg.train.grad_accum_steps} tokens per optimizer step")
        free, total = torch.cuda.mem_get_info()
        print(f"GPU free now: {free / 1024**3:.2f} GB of {total / 1024**3:.2f} GB (peak includes allocator overhead; keep margin)")


if __name__ == "__main__":
    main()
