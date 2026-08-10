# Discovery report — AARR / Sparse95

## Core finding

On Supra2-100M-Instruct, the tied embedding/unembedding matrix is strongly anisotropic across hidden coordinates. The top **39 / 768** dimensions by vocabulary-wide RMS contain **30.49%** of the embedding's squared energy. The learned final RMSNorm scale is positively aligned with this energy (`corr = +0.615`).

This creates a plausible readout bottleneck: a small set of coordinates receives disproportionate leverage when the final residual is converted into vocabulary logits.

## Intervention

AARR weakly counterweights embedding-coordinate energy in the final RMSNorm. The strongest compact variant found here, **AARR-Sparse95**, modifies only the top 5% high-energy coordinates:

```text
r_j = sqrt(mean_token E[token,j]^2)
g   = geometric_mean(r)

if r_j > percentile(r, 95):
    gamma'_j = gamma_j * (g / r_j)^0.05
```

No gradient, calibration dataset, adapter, or new parameter is needed.

## Strongest evidence

### Frozen 80-probe holdout

- Top-10: `70.0% -> 72.5%`
- Mean target rank: `30.14 -> 28.86`
- Median rank: `3 -> 2`
- Mean target log-probability: `-3.272 -> -3.191`
- Paired rank changes: `23 improved / 5 worsened / 52 same`
- Directional binomial tail among changed cases: `p ~= 4.56e-4`

### Matched perturbation control

On a separate 194-probe set, full AARR reached mean rank **17.22** versus baseline **18.38**. It beat every one of 24 shuffled-correction controls and 24 random matched-magnitude controls on mean rank.

### Language-model sanity check

Across three disjoint frozen WikiText regions, aggregate perplexity from mean NLL moved approximately:

`65.135 -> 64.756` (-0.58%)

Two regions improved and one regressed slightly, so the effect is not universal.

## Second mechanistic observation

The residual stream's per-coordinate RMS alignment with embedding-coordinate RMS is high at the input (`0.931`), nearly disappears after the first block (`0.048`), then progressively reappears through late depth, reaching `0.571` at the final residual.

We use the descriptive label **readout-geometry reconstitution** for this single-checkpoint pattern.

## Negative controls that matter

- Applying the same correction to the last block's internal post-attention RMSNorm did not help.
- Boosting low-energy coordinates was much weaker than damping high-energy ones.
- Random/permuted perturbations did not reproduce the rank gain.
- Some generations became worse or contradictory.
- One of three frozen WikiText regions regressed slightly.

These results suggest a **readout-local, high-energy-tail effect**, not a generic benefit from perturbing normalization weights.

## Scientific status

This is a promising mechanistic candidate, not yet evidence of a general Transformer law. The decisive next experiment is to freeze Sparse95 exactly and replicate it across independently trained tied-embedding checkpoints, including untied controls.
