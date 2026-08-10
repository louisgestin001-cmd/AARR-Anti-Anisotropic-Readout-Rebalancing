# Supra2-100M reproduction notes

This folder contains the transparent raw evaluator used for the single-checkpoint campaign. It does not require Hugging Face Transformers; it reconstructs the supplied 12-layer Qwen3 forward pass from the safetensors checkpoint and tokenizer JSON.

## Files

- `raw_qwen3.py` — minimal ByteLevel-BPE tokenizer + Qwen3 forward implementation.
- `probes_194.json` — fresh development/extended probe set.
- `probes_frozen_80.json` — probes created only after Sparse95 was frozen.
- `run_*_reference.py` — reference scripts from the actual campaign. They preserve the original experiment logic and paths and are included for auditability; adapt paths before rerunning elsewhere.

## WikiText source used

The LM checks used the `wikitext-2/test.txt` copy in the PyTorch examples repository. It contains `<unk>` placeholders, so it should be treated as a convenient public LM sanity set rather than a definitive modern benchmark.

For stronger replication, use a standard held-out corpus with a known preprocessing pipeline and pre-register it before looking at AARR results.
