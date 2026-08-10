# Result index

- `original_experiment_report.json` — initial 49-probe + prose holdout result.
- `extended_results.json` — 194 fresh probes, beta sweep, 1,024-token WikiText slice, norm correlations.
- `followup_results.json` — 48 matched random controls, activation-geometry depth profile, internal-location controls.
- `one_sided_ablation.json` — full vs high-only vs low-only correction.
- `sparse_threshold_search.json` — threshold/quantile exploration that led to Sparse95.
- `sparse_frozen_holdout.json` — frozen Sparse95 on 80 new probes and three disjoint WikiText regions.
- `generation_checks.json` — greedy generation comparisons.

The threshold-search file is **development data**, not a holdout. The frozen-holdout file was generated only after the Sparse95 rule had been fixed.
- `chatml_target_rank_stress.json` / `chatml_oneword_stress.json` — ChatML stress tests; useful for directional rank analysis, **not** valid absolute QA accuracy benchmarks because the model often does not place the expected answer token first.
