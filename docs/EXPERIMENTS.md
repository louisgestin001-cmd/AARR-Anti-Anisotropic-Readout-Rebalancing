# Experiments on Supra2-100M-Instruct

Checkpoint facts used in this study: Qwen3 decoder, 12 layers, hidden size 768, vocabulary 32,768, tied token embeddings, about 100.7M parameters.

## 1. Static geometry

- Embedding dimension RMS max/min: **5.289×**.
- Correlation between embedding-dimension RMS and final RMSNorm weight: **+0.615**.
- Top 5% of hidden dimensions (39/768) carry **30.49%** of total squared embedding energy.
- Top 1% carry **9.32%**.

These numbers motivated a readout-specific anisotropy intervention.

## 2. Activation geometry across depth

On a fixed 256-token WikiText-2 sample, correlation between per-dimension residual RMS and embedding-dimension RMS was:

| Residual stage | Correlation |
|---:|---:|
| embedding / stage 0 | 0.931 |
| 1 | 0.048 |
| 2 | 0.060 |
| 3 | 0.068 |
| 4 | 0.095 |
| 5 | 0.155 |
| 6 | 0.161 |
| 7 | 0.170 |
| 8 | 0.204 |
| 9 | 0.241 |
| 10 | 0.296 |
| 11 | 0.373 |
| 12 / final residual | **0.571** |

The embedding geometry is largely disrupted early, then progressively reappears near the output. We call this observation **readout-geometry reconstitution** as a descriptive label, not an established general phenomenon.

## 3. Full AARR on 194 fresh one-token probes

| Metric | Baseline | AARR β=0.05 |
|---|---:|---:|
| Top-1 | 22.68% | **23.20%** |
| Top-10 | 76.80% | **77.84%** |
| Mean rank | 18.38 | **17.22** |
| Mean target log-probability | -3.0480 | **-3.0364** |

Paired rank changes: **40 improved, 10 worsened, 144 unchanged**.

## 4. Matched random controls

The same-size log-space perturbation was randomly permuted or replaced by random directions (24 each). On the 194-probe set:

- AARR mean rank: **17.22**.
- 24 permuted controls: mean **18.37**, best **17.58**.
- 24 random controls: mean **18.41**, best **18.09**.

AARR beat all 48 matched controls on mean rank. This argues that the mapping from embedding energy to correction matters; merely perturbing the final RMSNorm by a similar amount does not reproduce the effect.

## 5. WikiText-2 copy from PyTorch examples

First 1,024 evaluated tokens:

| Edit | PPL | next-token top-1 |
|---|---:|---:|
| Baseline | 73.245 | 31.93% |
| Full AARR β=0.05 | **72.868** | 31.93% |
| Full AARR + global scale 0.95 | 72.365 | 31.93% |
| Global scale 0.95 only | **71.743** | 31.93% |

Important: the global scalar is ordinary confidence calibration and cannot change argmax. On this WikiText slice it explains more PPL gain than the geometry correction, so it is **not** evidence for AARR itself. Geometry-only is the relevant comparison.

## 6. One-sided ablation

On a 512-token working slice, damping high-energy dimensions was better than boosting low-energy dimensions. With β=0.05:

| Edit | PPL | Probe mean rank |
|---|---:|---:|
| Baseline | 59.642 | 18.38 |
| Full AARR | 59.163 | **17.22** |
| High-energy only | **59.137** | 17.30 |
| Low-energy only | 59.596 | 18.28 |

This motivated Sparse95.

## 7. Frozen AARR-Sparse95 holdout

After fixing `quantile=0.95`, `β=0.05`, no RMS-preserving rescale, no global scalar, we evaluated **80 new probes** that were not used to choose the sparse rule:

| Metric | Baseline | Sparse95 |
|---|---:|---:|
| Top-1 | 38.75% | 38.75% |
| Top-10 | 70.00% | **72.50%** |
| Mean rank | 30.14 | **28.86** |
| Median rank | 3 | **2** |
| Mean target log-probability | -3.2722 | **-3.1906** |

Paired rank changes: **23 improved, 5 worsened, 52 unchanged**. Directional exact binomial tail over changed cases: **p ≈ 4.56×10⁻⁴**.

### Three additional disjoint WikiText text regions

Equal-size 256-token regions were selected after the sparse rule had been frozen.

| Region | Baseline PPL | Sparse95 PPL | Δ |
|---|---:|---:|---:|
| 150k char offset | 54.385 | **53.707** | -1.25% |
| 500k char offset | 63.991 | **63.509** | -0.75% |
| 900k char offset | **79.405** | 79.611 | +0.26% |
| Aggregate from mean NLL | 65.135 | **64.756** | -0.58% |

This is encouraging but not universal: one of three regions regressed slightly, and next-token accuracy was mixed.

## 8. Internal-location negative control

Applying the same energy correction to `layer 11 post_attention_layernorm` did **not** reproduce the gain and slightly worsened the 64-probe control. The final readout location mattered. Applying it to the first input norm gave only a small improvement.

This supports an interface-specific interpretation rather than “any RMSNorm benefits from this transform.”

## 9. Generation checks

Greedy outputs remained mostly recognizable but were not uniformly better. For example, Sparse95 improved wording on some prompts, left some unchanged, and produced a worse contradiction for the ice-heating prompt (“will melt, but it will not melt”). Therefore AARR is not yet a drop-in quality upgrade.

All raw numbers are in `results/`.

## 10. ChatML target-rank stress test

The frozen 80-probe facts were also reframed through the checkpoint's ChatML template. Only 54 targets remained single-token after removing the leading space expected by raw completion prompts.

The model itself did **not** reliably emit the desired answer token first in this format, so top-1 accuracy is not meaningful as a QA score. As a target-rank stress test, however, Sparse95 moved mean rank **836.6 → 810.2** and target log-probability **-10.354 → -9.972**, with 47 ranks improving, 5 worsening, and 2 unchanged.

A second “answer with one word only” framing showed the same directional rank effect but remained a poor absolute QA protocol for this tiny instruct model. These tests are retained as stress tests only and are not part of the primary quality claim.
