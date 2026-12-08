# Multi-objective suite expansion (2026-12-08)

## What was added

The benchmark suite grew from 6 to 24 datasets (18 new, all public, no auth,
reproducible via `python benchmarks/fetch.py` — NFR-3). Motivation: settle the
Phase 4.5 default-flag question (uniform vs sobol/refine/warm) on a much wider
problem-shape coverage, especially fully-continuous multi-objective sets that
separate "multi-response-ness" from "categorical predictors" as the cause of
the energy_efficiency Sobol regression.

### MTR family (16 sets, Spyromitros-Xioufis et al. 2016, via OpenML)

Downloaded as ARFF by file_id (OpenML v1 name-search API is deprecated; ids
verified by scanning the active dataset list). Targets verified against headers:

| set | rows | predictors | targets | notes |
|---|---|---|---|---|
| andro | 49 | 30 | 6 | tiny-n; tight against n_init=28 |
| atp1d | 337 | 370 | 6 | 41 constant cols dropped |
| atp7d | 296 | 370 | 6 | 41 constant cols dropped |
| edm | 154 | 16 | 2 | |
| enb | 768 | 8 | 2 | |
| jura | 359 | 11 | 7 | OpenML says 7 metals; paper table says 3 — trust the data |
| osales | 639 | 401 | 12 | missing in every row → median-imputed |
| rf1 | 9005 | 64 | 8 | 120 missing rows dropped |
| rf2 | 7679 | 576 | 8 | 1446 missing rows dropped; widest set |
| scm1d | 9803 | 280 | 16 | |
| scm20d | 8966 | 61 | 16 | |
| scpf | 1137 | 23 | 3 | 994 rows' flag cols missing → median-imputed |
| sf1 | 323 | 10 | 3 | all-categorical predictors |
| sf2 | 1066 | 9 | 3 | area_largest constant → dropped |
| slump | 103 | 7 | 3 | 'Ccement' typo renamed |
| wq | 1060 | 16 | 14 | most targets of any set |

### UCI multi-objective sets (2)

| set | rows | predictors | targets | notes |
|---|---|---|---|---|
| air_quality (360) | 827 | 8 | 5 | -200 sentinel → NaN → dropna (8530/9357 rows had sentinels) |
| appliances (374) | 19735 | 26 | 2 | date column dropped |

oes10/oes97 are not in the OpenML active list (deprecated) — scm1d/scm20d
cover the 16-target regime.

## Cleaning rules (deterministic, documented in fetch.py docstring)

- Constant non-target columns dropped (PredictorSpec requires min < max).
- osales/scpf: median-impute missing feature values (row-drop infeasible).
- rf1/rf2: drop rows with missing feature values.
- air_quality: -200 → NaN, drop rows (827 survive).
- slump: rename misspelled 'Ccement' → 'cement'.
- sf1/sf2: 10 nominal feature columns kept as categorical predictors
  (string levels); canonical level labels via `_level_label`.
- All new responses: direction=minimize (gap metric is absolute; direction
  only orients the optimizer). Consistency over per-target semantics.

## New metric: mean_gap_pct_all ("the full picture")

`RoundStat.cumulative_best_all` tracks per-target cumulative bests (each in
its own direction); the harness row carries `mean_gap_pct_all` = mean of
per-target final gap % across ALL optimize responses (equals `final_gap_pct`
for single-target sets). Summary CSVs gain a `gap_all_pct` column. This
separates "does the mechanism help target #1 but hurt target #7?" from the
primary-only view.

## Grid

24 datasets × 4 Phase 4.5 configs × 3 seeds = 288 runs →
`results_mtr.csv` / `summary_mtr.csv` / `run_log_mtr.txt`.
Configs: uniform baseline; sobol; sobol+refine3; sobol+refine3+warm.
Old 6 datasets re-run in the same grid for a consistent table (baseline rows
double as regression check against results_p45.csv).

## Bug found by the grid (fixed 2026-12-08)

The first grid attempt crashed on scm1d (280 predictors) at run 214/288:
`validate_run` rejected a refined candidate `234.82100000000003` against spec
bound max `234.821`. Root cause: the L-BFGS refinement decode
`lo + u * (hi - lo)` does not reproduce `hi` exactly in float64 when `u ==
1.0` (optimizer hits the box boundary; `46.807 + (234.821 - 46.807)` rounds
to `234.82100000000003`). This is a latent Phase 4.5 bug — the refine path
never ran on high-dimensional sets before.

Fix (TDD, `tests/test_refine_bounds.py`): clip decoded refinement values to
`[min, max]` in `candidates._refine_optimal`. Two regression tests: one with
a stubbed optimizer returning U=1.0 everywhere, one with the real L-BFGS-B.

Harness hardening in the same commit: ConvergenceWarning filter (the unfiltered
warning spam had grown the run log to 217 MB) and per-dataset try/except in
the --phase45 loop so one bad dataset no longer kills a multi-hour grid.

## Verdict (filled after grid completes)

_pending_
