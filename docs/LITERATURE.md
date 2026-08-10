# Closest prior work / novelty caution

A quick literature search found several adjacent lines of work:

1. **Understanding Token Probability Encoding in Output Embeddings** (Cho et al., 2024), arXiv:2406.01468. Shows sparse probability/frequency information in output embeddings and causal steering through that structure.
2. **Confidence Regulation Neurons in Language Models** (Stolfo et al., 2024), arXiv:2406.16254. Studies final-layer components that regulate confidence through LayerNorm-mediated effects and unembedding-related directions.
3. **Not a nuisance but a useful heuristic: Outlier dimensions favor frequent tokens in language models** (Macocco et al., 2025), arXiv:2503.21718. Connects last-layer outlier dimensions to frequent-token preference.
4. **Rethinking Weight Tying: Pseudo-Inverse Tying for Stable LM Training and Updates** (Gu et al., 2026), arXiv:2602.04556. Treats the embedding/unembedding interface as a potentially unstable coupled projection.
5. **Weight Tying Biases Token Embeddings Towards the Output Space** (Lopardo et al., 2026), arXiv:2603.26663. Finds that tied embeddings are shaped strongly by output-side gradients and affect layerwise semantics.

In the search performed for this project, we did **not** find the exact AARR rule “compute per-hidden-dimension RMS from the tied embedding matrix and counterweight the final RMSNorm, especially only its high-energy tail.” That is not proof of novelty. A thorough prior-art review and multi-model replication are required before making a novelty claim.

6. **A Unified View of Attention and Residual Sinks: Outlier-Driven Rescaling is Essential for Transformer Training** (Qiu et al., 2026), arXiv:2601.22966. Shows that activation outliers can have functional rescaling roles with normalization. This is an important caution: AARR should not assume all outlier structure is harmful. The present method targets embedding-coordinate energy at the final readout, not activation sinks in the residual stream.
7. **Dense Supervision Is Not Enough: The Readout Blind Spot in Looped Language Models** (Sharma & Vu, 2026), arXiv:2606.24898. Uses “readout blind spot” in a different looped-model context, reinforcing the general idea that what a readout exposes need not fully characterize hidden-state dynamics.
