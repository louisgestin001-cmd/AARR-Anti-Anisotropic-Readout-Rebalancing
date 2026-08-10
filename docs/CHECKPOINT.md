# Checkpoint provenance

Tested checkpoint: **Supra2-100M-Instruct** (Qwen3 architecture), supplied as a single safetensors file.

- Parameters: 100,684,032
- Hidden size: 768
- Layers: 12
- Attention heads: 12 query / 4 key-value
- Vocabulary: 32,768
- Tied word embeddings: yes
- Context config: 2,048 (README says training was at 1,024)

Exact SHA-256 hashes are stored in `results/hashes.json`.

Two older model files sampled from the project library were checked and were byte-identical to this checkpoint, so they were **not** counted as independent replications.
