# Method

## Hypothesis

A Transformer can contain useful latent information that is not optimally expressed by its vocabulary readout. In tied-embedding models, the shared embedding/unembedding matrix can be highly anisotropic across hidden dimensions. A final RMSNorm with weights positively aligned to those high-energy dimensions can further increase their influence on logits.

AARR tests a very narrow intervention: change only the final normalization weights, using geometry measured directly from the embedding matrix. No gradients or training examples are required to construct the geometry correction.

## Full AARR

For tied embedding/unembedding matrix `E ∈ R^(V×d)` and final RMSNorm weights `γ ∈ R^d`:

```text
r_j = sqrt(mean_t E[t,j]^2)
g   = geometric_mean(r)
γ'_j = γ_j * (g / r_j)^β
```

The initial experiments used `β = 0.05`. Optional global logit scaling is treated as a **separate calibration ablation**, not part of the causal geometry claim.

## Sparse AARR (AARR-Sparse95)

The follow-up found that most of the useful effect came from damping the strongest embedding-energy dimensions rather than boosting weak dimensions.

The frozen sparse rule was therefore:

```text
Q = 95th percentile of r
if r_j > Q:
    γ'_j = γ_j * (g / r_j)^0.05
else:
    γ'_j = γ_j
```

No global RMS renormalization and no global logit scale are used in the sparse frozen rule. On Supra2-100M-Instruct this changes exactly **39 of 768** final RMSNorm coefficients.

## Why this is interesting

The intervention is not a learned adapter. It is a deterministic function of two existing tensors: the tied embedding matrix and the final normalization vector. If the effect replicates across independently trained checkpoints, it would support the broader hypothesis that part of model capability can be bottlenecked by a miscalibrated latent→vocabulary interface rather than missing internal representation.

## What AARR is not

- It does not add knowledge.
- It does not repair arbitrary reasoning failures.
- It is not guaranteed to improve every prompt or every perplexity segment.
- The current evidence is from one checkpoint; generality is unproven.
