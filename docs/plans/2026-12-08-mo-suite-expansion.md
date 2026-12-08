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

## Verdict (2026-12-08, expanded grid complete)

**Option A confirmed: `uniform` / `refine_top_k=0` / `warm_start=False` stay the
global defaults.** The 288-run grid (24 datasets × 4 configs × 3 seeds, zero
failures) reproduces the Phase 4.5 baseline exactly on all 6 legacy datasets
(diff +0.000), then extends coverage 4×. No pool strategy earns a blanket
default:

- **14/24 datasets are ties** — every config lands on the same optimum.
- **Strict winners split**: uniform 4 (appliances, atp1d, energy_efficiency,
  stress_d15_m10), sobol/0 3 (air_quality, enb, atp7d), sobol/3+warm 2
  (wine_white, rf2), sobol/3 1 (rf1).
- **sobol vs uniform: better 6, worse 7, tie 11** (gap_all_pct). refine: 5/6/13.
  warm: 5/4/15. Nothing dominates.
- **No problem-shape rule separates sobol's wins from its losses**: enb
  (8 predictors / 2 responses) favors sobol; energy_efficiency (8 predictors /
  2 responses — same shape) strongly disfavors it (gap_all 11.4 → 17.6, +54%
  relative; gap_pct 15.7 → 25.1 matches the p45 baseline). The energy_efficiency
  Sobol regression is real and confirmed on both metrics. appliances is a new
  finding: sobol 11% worse (120 → 133.3).
- **Metric caveats**: 5 datasets are degenerate for gap_all (osales/scpf/sf1/
  sf2/wq = 0.0% everywhere — gbest=0 denominators); gap_all > 100% on
  air_quality/appliances/jura/scm1d/scm20d is the |gbest| denominator artifact
  for near-zero minimize targets — within-dataset config ordering stays valid
  (config-independent denominators), cross-dataset gap_all comparison does not.
- **Wall time**: sobol/0 runs ~10–30% faster per round than uniform; refine
  ~2×; warm in between. Speed never decided the gap ordering.

Conclusion: sobol/refine/warm ship opt-in (as since Phase 4.5); the
default-flag question is closed. Phase 5 (M4 web UI) awaits go-ahead.

### Shape trends (addendum, 2026-12-08)

- **Shape alone does not predict the winner.** Two same-shape pairs give
  opposite verdicts: enb vs energy_efficiency (both 768 rows × 8 predictors ×
  2 responses — sobol wins one, uniform the other by +54% relative) and atp1d
  vs atp7d (both ~300 rows × 370 predictors × 6 responses — uniform vs sobol).
  Rows, dimensionality, and response count carry no predictive power on their
  own; the winner is decided by internal data structure (correlations,
  landscape ruggedness, GP fit quality), which is invisible from shape metadata.
- **Very high response counts (≥12) make the strategy question moot:** osales
  (12), wq (14), scm1d (16), scm20d (16) are all ties — every config converges
  to the same optimum at this protocol scale (or the per-target mean is diluted
  by easy targets).
- **Timing is the one 100%-consistent trend:** sobol/0 is faster per round than
  uniform on 24/24 datasets; refine is slower on 20/24. Speed never co-decided
  the quality ordering.
- **Implication:** a shape-based auto-routing rule is not supportable; uniform
  default + opt-in knobs is the right product shape. Future possibility (Phase
  5+): a per-study probe that measures the landscape before recommending a
  pool strategy.
