# AARR — Anti-Anisotropic Readout Rebalancing

**Data-free post-training weight surgery for the latent→vocabulary interface of tied-embedding Transformers.**

AARR starts from a simple hypothesis: a language model can possess a useful internal representation while expressing it imperfectly because the final readout geometry over-amplifies a small set of hidden dimensions.

On the supplied **Supra2-100M-Instruct / Qwen3** checkpoint, only 5% of embedding dimensions (39/768) carry **30.49% of total squared embedding energy**. The final RMSNorm is positively correlated with embedding dimension RMS (`r = +0.615`), so it tends to reinforce rather than cancel this anisotropy.

AARR changes the final RMSNorm weights using only the embedding matrix. No gradients, adapters, added parameters, or training examples are required to construct the correction.

> **Status:** promising single-checkpoint mechanistic result. Not yet a general law, not yet a claimed major discovery.

## The sparse rule

For tied embedding matrix `E` and final RMSNorm `γ`:

```text
r_j = sqrt(mean_token E[token,j]^2)
g   = geometric_mean(r)
Q   = 95th percentile(r)

if r_j > Q:
    γ'_j = γ_j * (g / r_j)^0.05
else:
    γ'_j = γ_j
```

On this model that changes exactly **39 coefficients**, or about **0.0000387% of all 100,684,032 parameters**.

## Frozen holdout result

After the Sparse95 rule was fixed, it was tested on 80 new one-token probes:

| | Baseline | AARR-Sparse95 |
|---|---:|---:|
| Top-1 | 38.75% | 38.75% |
| Top-10 | 70.00% | **72.50%** |
| Mean rank | 30.14 | **28.86** |
| Median rank | 3 | **2** |
| Mean target log-probability | -3.272 | **-3.191** |

Rank changes were **23 improved / 5 worsened / 52 unchanged** (`p ≈ 4.56×10⁻⁴` directional binomial tail among changed cases).

Across three additional disjoint WikiText regions, aggregate perplexity moved from **65.135 → 64.756** (~0.58% lower), with 2/3 regions improving and 1/3 slightly regressing.

![Frozen holdout](docs/figures/frozen_holdout.png)

## Why the geometry mapping matters

On a separate 194-probe set, full AARR (`β=0.05`) reduced mean target rank **18.38 → 17.22**. Forty-eight perturbations with matched magnitude were tested: 24 shuffled AARR corrections and 24 random log-space perturbations. AARR beat **all 48** on mean rank (best shuffled control: 17.58; best random: 18.09).

This is evidence that the specific embedding-energy→final-norm mapping matters, not simply changing the final RMSNorm a little.

![Matched perturbation controls](docs/figures/matched_controls.png)

## A second observation: late readout-geometry reconstitution

On a fixed WikiText sample, correlation between residual per-dimension RMS and embedding-dimension RMS dropped from **0.931 at the embedding** to **0.048 after layer 1**, then climbed progressively in late layers to **0.571 at the final residual**.

This suggests that the network reconstructs alignment with its vocabulary geometry near the output. It is a descriptive single-model observation, not yet a universal Transformer property.

![Activation geometry](docs/figures/activation_geometry.png)

## Quick start

```bash
pip install -e .

# 1) Inspect a checkpoint
aarr analyze model.safetensors

# 2) Create the sparse data-free patch
aarr patch model.safetensors aarr_patch.safetensors \
  --mode sparse-high --quantile 0.95 --beta 0.05

# 3) Apply it
aarr apply model.safetensors aarr_patch.safetensors model_aarr.safetensors
```

The CLI auto-detects common embedding/final-norm tensor names; custom keys can be provided explicitly.

## Reproduce this checkpoint's patch

The repo includes:

- `patches/supra2-100m-aarr-sparse95.safetensors` — frozen sparse patch;
- `patches/supra2-100m-aarr-sparse95.json` — manifest with changed indices;
- `results/` — every raw result from the campaign;
- `experiments/supra2/` — the minimal raw Qwen3 evaluator and reference experiment scripts.

The model weights are **not included**.

## Important negative results

AARR is not a free lunch:

- one of three frozen WikiText regions regressed slightly in perplexity;
- next-token top-1 on prose was mixed;
- applying the same correction inside the last Transformer block did not help;
- some greedy generations became worse or contradictory;
- arithmetic log-probability did not improve uniformly.

These failures are intentionally included because they constrain the mechanism.

## What would make this scientifically strong?

The next milestone is not more tuning on Supra2-100M. It is **pre-registered cross-model replication**:

1. freeze `β=0.05` and `q=0.95`;
2. run unchanged on ≥5 independently trained tied-embedding checkpoints;
3. include untied-embedding controls;
4. evaluate standard held-out LM perplexity and downstream benchmarks;
5. report failures as well as successes.

If the same embedding-energy concentration, late geometry reconstitution, and sparse readout correction recur across models, the phenomenon becomes much more interesting.

## Documentation

- [Method](docs/METHOD.md)
- [Mechanistic sketch](docs/THEORY.md)
- [Experiments](docs/EXPERIMENTS.md)
- [Closest prior work](docs/LITERATURE.md)
- [Raw result index](results/RESULTS.md)

## License

Code: MIT. The tested checkpoint is external and is not redistributed by this repository.
