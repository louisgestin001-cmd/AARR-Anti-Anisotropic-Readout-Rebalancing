# Mechanistic sketch

For a final residual state `h`, RMSNorm scale `γ`, and tied unembedding `E`, token logits are approximately

```text
z_t = Σ_j E[t,j] * γ_j * h_j / RMS(h)
```

Define the vocabulary-wide RMS of coordinate `j`:

```text
r_j = sqrt(mean_t E[t,j]^2)
```

If hidden coordinates had comparable normalized variance, a rough scale for coordinate `j`'s vocabulary-wide logit influence is

```text
A_j ∝ r_j * |γ_j|.
```

On the studied checkpoint, `r_j` has a long high-energy tail and is positively correlated with `γ_j`. Therefore the learned final normalization can reinforce the same coordinates that already have large vocabulary projection energy.

AARR applies a weak inverse power law:

```text
γ'_j = γ_j * (g / r_j)^β
```

so the rough coordinate influence changes from `r_j |γ_j|` toward `r_j^(1-β) |γ_j|` for the edited dimensions.

For Sparse95, only the top 5% high-energy dimensions are changed. On this checkpoint:

- baseline `CV(r * |γ|) = 0.811`;
- Sparse95 `CV(r * |γ'|) = 0.768`;
- the top-5% coordinates account for about **54.6%** of squared `r*|γ|` influence before the edit and **51.8%** afterward.

This is deliberately a *small* correction. Stronger equalization improves some probe ranks but eventually worsens language-model likelihood, indicating that the anisotropy is partly functional rather than pure noise.

## Falsifiable prediction

Across tied-embedding checkpoints, AARR should help most when all three are large:

1. concentration of embedding energy across hidden coordinates;
2. positive alignment between embedding energy and final normalization scale;
3. late residual alignment with the unembedding coordinate geometry.

If improvement does not correlate with those quantities across models, this mechanistic explanation should be rejected or revised.
