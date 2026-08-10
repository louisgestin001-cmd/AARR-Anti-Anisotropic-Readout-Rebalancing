# Replication roadmap

The current single-checkpoint result should be treated as a mechanism candidate. The next experiments should be frozen before execution.

## Phase A — direct replication

Keep the rule fixed:

- `mode=sparse-high`
- `quantile=0.95`
- `beta=0.05`
- no global scale
- no RMS-preserving rescale

Run it unchanged on at least five independently trained tied-embedding LMs. Record geometry statistics before evaluating quality.

## Phase B — controls

- Untied embedding/unembedding models.
- Random/permuted correction matched in log-space magnitude.
- Same correction applied to internal RMSNorms.
- Suppress random 5% coordinate sets.
- Top-energy coordinates selected from an unrelated checkpoint.

## Phase C — evaluation

- Held-out LM perplexity on multiple corpora.
- ARC / HellaSwag / PIQA / MMLU-style scoring where appropriate for model size.
- Calibration metrics separated from ranking metrics.
- Greedy and sampled generation regression suite.
- Rare/frequent-token stratification.

## Phase D — mechanistic tests

Test whether improvement magnitude is predicted by:

1. embedding energy concentration;
2. correlation between embedding RMS and final norm weights;
3. late residual↔embedding geometry reconstitution;
4. tied vs untied readout;
5. fraction of logit variance carried by the high-energy coordinate tail.

A convincing result is a cross-model relationship, not another optimized number on Supra2-100M.
