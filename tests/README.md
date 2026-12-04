# Tests

Run the complete suite from the repository root:

```bash
pytest
```

Run a focused test module while iterating:

```bash
pytest tests/test_cleaning.py -q
pytest tests/test_model.py tests/test_decode.py -q
```

The tests cover numerical/model components (`attention`, `embeddings`, `model`), configuration and
training utilities, text cleaning and SentencePiece handling, token-cache/batch behavior, decoding
and evaluation, and ONNX export behavior. Most unit tests use small synthetic inputs and do not
need training corpora or a GPU; tests that need optional dependencies require those dependencies
to be installed.
