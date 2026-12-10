# FormuLab — Next Phases Plan

**Date:** 2026-12-05 · **Owner:** Chris · **Baseline:** M2 complete + M2.5 benchmarks (this session)

## Where we are

| Milestone | Scope | Status |
|-----------|-------|--------|
| M0–M2 | Engine + CLI: specs, CSV import, GP surrogates, EI/desirability acquisition, constraints, rounding, exploration | ✅ done (94 tests, CI green) |
| M2.5 | Benchmark harness on public data + first performance stats | ✅ done this session |
| Phase 2 | NFR-2 performance: CV kernel reuse, parallel fits, optimizer knobs | ✅ closed 2026-12-07 — NFR-2 relaxed to regression guard (quality over speed) |
| M3 | Model ensembles (kernel ensemble + Bayesian RF) | ✅ done 2026-12-07 — shipped opt-in; gp stays default (see verdict) |
| M4 | Web UI (Streamlit — user decision 2026-12-08, replaces FastAPI + Jinja2) | ✅ shipped 2026-12-08; completed with M5 analysis pages 2026-12-10 (12 pages) |
| Phase 4.5 | Algorithm hardening: Sobol pool, L-BFGS refinement, GP warm-start | ✅ closed 2026-12-08 — uniform stays default; 288-run grid verdict in docs/plans/2026-12-08-mo-suite-expansion.md |
| Phase 5.5 (proposed) | Per-study landscape probe | — proposed 2026-12-08 |
| M5 | Polish (Pareto viz, sensitivity, export, docs) | ✅ shipped 2026-12-10 — see docs/algorithm.md Stage 8 + PRD milestone row |

### M2.5 benchmark baseline (3 seeds × 6 datasets × 2 methods, `benchmarks/results/`)

Mean gap to dataset optimum (lower = better), formulab vs random baseline:

- energy_efficiency: **15.7% vs 25.5%** — clearest optimizer win (seed 2: 45.6% vs 75.2%)
- auto_mpg: 15.2% vs 16.6% — small win
- wine_red / wine_white: ~12–14% vs ~13–15% — near tie (coarse ordinal response)
- concrete / stress: identical — see protocol caveat below

**Findings that shape the plan:**

1. **NFR-2 violated at target scale.** Stress study (n=200 init, d=15, m=10): 8.7 s/round
   vs the <5 s requirement. GP hyperparameter fits dominate (lbfgs convergence warnings
   on every fit). Ensembles (M3) will multiply this 3–4× — fix the cost structure first.
2. **k-NN oracle saturates on dense datasets.** With k=5 neighbors over 400–1000 real
   rows, candidate "true" values collapse toward local real-data averages; formulab and
   random converge to identical results on concrete/stress. The protocol is honest but
   compressed — real lab data (sparse, noisy, expensive) is the actual test. Document
   this caveat wherever results are quoted.
3. **R1 (small-n overfitting) is real and measured.** CV R² negative on wine (both) and
   concrete at n=28–48 with 8–11 predictors; positive on energy (0.31) and auto_mpg
   (0.39). This is the baseline M3 ensembles must beat.
4. **Two direction-handling bugs found and fixed this session** (single-objective
   minimize was maximized; single-objective target was maximized instead of band-seeking).
   Both now regression-tested.

## Phase plan

### Phase 1 — M2.5 benchmarks ✅ (done 2026-12-05)

`benchmarks/fetch.py` (reproducible UCI acquisition), `formulab.benchmarks` harness
(simulated lab loop: k-NN oracle, formulab vs random), `benchmarks/run_benchmarks.py`
(36 runs → results.csv/summary.csv). Baseline committed.

### Phase 2 — NFR-2 performance ✅ (closed 2026-12-07)

Original goal: fit + batch generation <5 s at n≤200, d=15, m=10. Outcome: target-scale
round time 99 s → ~17 s (default restarts=3) / ~8 s (restarts=0). **NFR-2 relaxed by
Chris on 2026-12-07 (quality over speed):** in lab-in-the-loop work the physical
experiments (hours–days) dominate turnaround, so round latency is kept only as a
regression tripwire — gate retargeted to mean < 30 s (`tests/test_performance.py`).

What landed:

- CV fold models reuse the main fit's optimized kernel (clone + optimizer=None) — removed
  the hidden ~5× cost multiplier profiling uncovered
- Parallel per-response fits (joblib loky, `n_jobs=-1` at both call sites) — ~2.1× on 4
  cores; numerically identical to serial with a pinned random_state (regression-tested)
- `n_restarts_optimizer` + `random_state` knobs; opt-in `isotropic=True` fast mode
  (single shared length scale; ARD stays the default for quality)
- Mechanism tests: restarts/random_state acceptance, parallel==serial determinism, CV
  tracks learnable signal, isotropic mode structure

Pitfall found: scipy 1.18.1 L-BFGS-B short-circuits when *all* kernel bounds are
degenerate and returns a result without `nit`, crashing sklearn's result check — a
fully "fixed kernel" mode is a dead end on this stack.

### Phase 3 — M3 model ensembles ✅ (done 2026-12-07)

PRD scope: kernel-ensemble GPs per response (Matérn-5/2, Matérn-3/2, RBF) + Bayesian
random forest second opinion; disagreement-inflated uncertainty; exploratory batches use
max-across-models uncertainty; per-model predictions reported side by side.

- [x] `model.py`: `EnsembleModel` — mean = weighted average, std² = Σwᵢσᵢ² + λ·Σwᵢ(μᵢ−mean)² (λ configurable); `KERNEL_FAMILIES`; `RFModel` (per-tree variance proxy, documented as proxy); `fit_ensemble_response_models`; `SurrogateModel` alias
- [x] RF second opinion: sklearn RandomForest per-tree variance as uncertainty proxy (docstring documents the proxy nature; uncertainty-grows-away-from-data regression-tested)
- [x] `acquisition.py`: explore path uses max-across-member stds (`member_stds`); gp mode unchanged (regression-tested); CLI `--model gp|ensemble|ensemble+rf` with per-member `{resp}_mean__{family}` columns; CLI `--seed` now wires through to model fits (NFR-1)
- [x] Benchmark comparison vs M2.5 baseline: `benchmarks/results/results_m3.csv` (5 datasets × 3 seeds × gp/ensemble/ensemble+rf)
- [x] Acceptance verdict (below); TDD throughout (contracts committed RED first, implementation GREEN, 121 tests)

**Acceptance verdict: ensemble does not earn its keep as the default — gp stays default;
ensemble/ensemble+rf ship as opt-in `--model` modes.**

Measured (mean over 3 seeds, protocol scale, `results_m3.csv`):

- Gap-to-optimum: ensemble ties gp on 4/5 datasets, loses on wine_red (12.5% vs 11.7%) and
  auto_mpg (15.6% vs 15.2%). It never strictly wins on the decision metric.
- CV R²: ensemble beats gp on 5/6 datasets but the margins are small (+0.03–0.05).
  wine_red's degradation (-0.34 vs +0.11) is structure-driven, not ensemble-driven:
  the quality response is coarse ordinal (6–7 distinct values), so at n=28–48 CV R² is
  noise-dominated for any surrogate (gp ranges -0.03..+0.21 across seeds), and the
  ensemble mean is dragged by a single catastrophic fold (-7.33 at seed 0). On plain
  48-row real-data subsets the 3-kernel ensemble scores +0.114 ≈ gp's +0.101. The
  member that genuinely mismatches coarse ordinal responses is RF (-0.309 mean CV R²
  on wine_red vs +0.10 for every GP family) — tree splits on few distinct values are
  high-variance at small n.
- Wall time: ensemble ≈ 1.1–2.3× gp, ensemble+rf ≈ 2.1–8.8× gp. Acceptable under the
  relaxed NFR-2, but buying it costs quality on wine_red without buying gap improvement.

The M2.5 "negative CV R² on wine/concrete" finding (R1) was largely an artifact of the
weak optimizer budget (restarts=1 era): Phase 2's restarts=3 + CV kernel reuse already
lifted gp to positive CV R² on wine_red (+0.11) and concrete (+0.30) without any
ensemble. The ensemble's marginal R² gain is real but small; the decision metric (gap)
is unchanged. Honest report per the acceptance rule: keep gp default, revisit ensembles
if real sparse lab data shows member diversity paying off (the `weights=` /
`lambda_disagreement=` knobs exist for exactly that experiment).

### Phase 4 — Study persistence & iteration loop (FR-1, FR-10, FR-11, FR-12, NFR-4) ✅ (done 2026-12-07)

Gap identified in review: the CLI is stateless per invocation; the PRD workflow loop
(create → import → request → export → ingest → repeat → convergence) has no owner yet.
This is the prerequisite for M4 — the web UI sits on the store, not the other way around.

- [x] File-based study store: `~/.formulab/studies/<name>/` (spec JSON, runs JSONL append-only log with last-wins effective view, immutable iteration JSONL log) — `src/formulab/store.py`, root via `FORMULAB_HOME` env
- [x] CLI: `formulab study create|list|show|archive|rename`, `formulab results ingest` (match by run_id; failed runs excluded from training, kept in history), `optimize --study` (mutually exclusive with `--spec/--data`)
- [x] Convergence signals (FR-11/G8): best observed + predicted improvement per iteration, interval width, stability flag when best unchanged N iterations — `src/formulab/convergence.py`, printed by `optimize --study` / `study show`
- [x] Audit trail (NFR-4): every optimize iteration logged with version + config hash + seed + candidates + outcomes (`iterations.jsonl`)
- [x] Acceptance: full workflow loop runnable end-to-end from CLI (manual smoke test on wine_red: create → ingest 28 → optimize --study → show/list → archive blocks writes, rename works; `test_full_workflow_loop` + 13 CLI contract tests); benchmark harness drives the persisted loop — `run_benchmarks.py --loop` (`results_p4.csv`: 6 datasets × 3 seeds)

**Acceptance verdict: PASS.**

- Gap-to-optimum matches the M3 gp simulate baseline **exactly on all 6 datasets**
  (auto_mpg 15.193%, concrete 7.668%, energy 15.652%, stress 30.930%, wine_red
  11.667%, wine_white 14.074%) — the persistence layer is math-transparent: same GP
  fits, same candidate seeds, same oracle protocol; NFR-1 determinism survives the store.
- Round time 0.39–1.68 s (M3 gp avg was 0.64 s) — store overhead negligible.
- Stability flag (G8) fires on 11/18 runs; convergence report (best observed + predicted
  improvement + interval width + stability streak) printed by `optimize --study` / `study show`.
- Bug caught by the acceptance run and fixed with a regression test (`e460ba9`): pandas
  re-infers numeric-string categorical columns (energy `orientation` levels '2'..'5')
  as int when `study_loop` reads the candidates CSV back — fixed via explicit dtype map.
- Suite: 179 passed. TDD throughout (RED contracts `79fdebb`, GREEN `e3c691b`).

### Phase 4.5 — algorithm hardening (acquisition QMC pool, L-BFGS refinement, warm-start) ✅ (closed 2026-12-08)

Authorized 2026-12-07 after the confidence assessment identified pool-based
acquisition in medium dimensions as the one measured weakness. Three mechanisms,
each TDD'd (RED contracts `99de6ac`, GREEN `8f2de6e`):

1. **Sobol QMC candidate pool** — `sample_feasible_points(..., method="sobol")`:
   scrambled Sobol coverage for free continuous dims (`random_base2(k)`, prefix-sliced
   to n), Dirichlet rejection kept for sum groups, round-robin categorical levels.
   `generate_candidates(..., pool_method=)`; CLI/benchmarks expose `--pool-method`.
2. **L-BFGS-B refinement** — `src/formulab/refine.py` `lbfgs_refine()` (central-difference
   FD gradient, quadratic penalty for linear constraints, `maxls=50`); polish-only
   guarantee (a refined candidate replaces its start only when its acquisition score
   is no worse). `generate_candidates(..., refine_top_k=)`; `--refine-top-k`.
3. **GP hyperparameter warm-start** — `ResponseModel(theta0=)` length-guarded kernel
   seed + `.theta` property; `store.last_theta()` robust scan; CLI records theta in
   every iteration audit record (even with `--no-warm-start`) and seeds the next
   iteration from it; `simulate(..., warm_start=)` carries theta across rounds.

**Acceptance verdict (`results_p45.csv`, 6 datasets × 4 configs × 3 seeds = 72 runs;
mean gap % of |dataset-best|, lower is better):**

| dataset | uniform (baseline) | sobol | sobol+refine3 | sobol+refine3+warm |
|---|---|---|---|---|
| auto_mpg | 15.193 | 13.948 | 12.189 | **12.060** |
| wine_white | 14.074 | 14.815 | 13.333 | **12.593** |
| energy_efficiency | **15.652** | 25.103 | 25.491 | 25.225 |
| concrete | 7.668 | 7.668 | 7.668 | 7.668 |
| stress_d15_m10 | 30.930 | 30.930 | 30.930 | 30.930 |
| wine_red | 11.667 | 11.667 | 11.667 | 11.667 |

**Verdict: mechanisms ship as opt-in; uniform pool stays the default.** Per the
acceptance rule (beat/match the default on the benchmark, else report honestly and
keep the old path default):

- **Sobol pool + L-BFGS refinement + warm-start win on auto_mpg** (15.19 → 12.06,
  −3.13 pts) and **wine_white** (14.07 → 12.59, −1.48 pts) — the medium-dimensional
  box problems where low-discrepancy coverage + gradient polish pay off. Each
  mechanism adds measurable value on top of the last on auto_mpg (13.95 → 12.19 → 12.06).
- **Sobol pool regresses energy_efficiency hard** (15.65 → 25.10, +9.45 pts). The
  regression appears at `refine=0, warm=0`, so it is the **pool sampler**, not
  refinement. Mechanism: energy_efficiency is the only dataset with categorical
  predictors (4-level unordered `orientation`, 6-level ordered `glazing_distribution`)
  *and* 2 correlated minimize responses; round-robin categorical assignment aliases
  with the Sobol row structure, producing a degenerate categorical×continuous design
  the GP fits poorly. This is a real structural limitation of the current sobol pool,
not noise — it is consistent across all 3 seeds.
- concrete / stress / wine_red are **identical across all configs** (oracle-saturated:
  the benchmark protocol's best-observed ceiling binds before the pool does).

**Decision:** keep `pool_method="uniform"` as the default everywhere (CLI, benchmarks,
simulate). The sobol/refine/warm knobs are opt-in flags (`--pool-method sobol`,
`--refine-top-k K`, `--warm-start`) for users on continuous-box problems like
auto_mpg/wine_white. The energy_efficiency categorical-aliasing issue is recorded as
tech debt below; fixing it (e.g. stratified/shuffled categorical assignment instead of
round-robin, or Sobol only over continuous dims with categoricals drawn independently)
is a candidate for a later hardening pass, not a Phase 4.5 blocker.

- Suite: 201 passed (179 baseline + 22 new Phase 4.5 contract tests). ruff clean.

### Phase 5 — M4 web UI ✅ (shipped 2026-12-08; M5 analysis pages 2026-12-10)

**Stack decision (Chris, 2026-12-08): Streamlit, replacing the planned FastAPI +
Jinja2.** Streamlit is session-scoped and single-process, which fits the resolved
"single computer at a time" deployment decision; the file store stays (no SQLite
swap — the JSONL layout keeps one cheap if ever needed).

First iteration (`src/formulab/webapp.py`, `streamlit>=1.32` extra):

- [x] Pure UI layer over existing engine seams — candidate generation calls
  `formulab.cli._cmd_optimize_study`; all persistence goes through `formulab.store`.
  No new storage format, so web UI and CLI stay interchangeable and NFR-4's audit
  trail (`runs.jsonl` / `iterations.jsonl`) is shared for free.
- [x] Pages: Overview (run-state metrics, predictor/response tables incl.
  categorical levels, convergence report + trajectory chart), New study (pasted or
  uploaded spec JSON), Data (effective runs table), Request candidates (full engine
  knob surface: n, seed, explore, model, target, weights, constraints, rounding,
  cold start; batch table + CSV download), Ingest results (paste CSV or upload).
- [x] Widget keys are the stable contract, pinned by `tests/test_webapp.py`
  (9 AppTest contract tests; headless, no server, no port).
- [x] Bug found via the new tests and fixed TDD: `cv_report` fold count collapsed
  to `KFold(n_splits=1)` for 5–9 training runs (`n // 5 or 2` — 1 is truthy);
  now `max(2, n // 5)` in all three implementations (`cc31404` RED → `b212ca8`).
- [x] Live smoke test: `streamlit run` serves health `ok` + app shell on :8501.
- Suite: 239 passed.

Deferred to later M4 iterations: manual row editing with validation report (FR-4),
Pareto/interaction views (M5), auth (non-goal v1).

### Phase 5.5 — Per-study landscape probe (proposed, 2026-12-08)

Motivation (288-run MO grid, docs/plans/2026-12-08-mo-suite-expansion.md): no
problem-*shape* statistic (rows × predictors × categorical count × response count)
predicts which search strategy wins — same-shape dataset pairs give opposite
verdicts (enb vs energy_efficiency; atp1d vs atp7d). The deciding factor is
internal landscape structure — predictor–response correlations, ruggedness, GP
fit quality — which is invisible from metadata alone. A static default will
therefore always be wrong for some studies; measure instead of guessing.

Proposal:

1. **Landscape measurement.** On the study's observed runs: CV R² per response
   for the default GP, fitted ARD length-scale profile (which predictors the GP
   believes matter), predictor–response and response–response correlation
   structure, and a ruggedness estimate (variance of run-to-run response change).
2. **Recommendation.** Map the measured structure to pool/acquisition settings
   (e.g., smooth low-rank structure → Sobol pool helps; rugged/high-noise →
   uniform + exploration weight). Rules are derived from the measured grid
   evidence, not assumed.
3. **Optional pilot.** Run 2–3 mini-rounds per pool strategy on the live study
   and compare composite-desirability improvement per wall-second; recommend the
   winner with the numbers shown.
4. **Surface in M4.** The probe output becomes a "study health" panel in the web
   UI (Phase 5) — the recommendation is shown with its evidence, never applied
   silently.

Graceful degradation: below ~30 observed runs per study the CV estimates are not
meaningful (R1 small-n overfitting is measured and real), so the probe reports
"insufficient data" rather than a recommendation.

Status: **proposed, unscheduled.** Prerequisite for scheduling: Chris's go.

### Phase 6 — M5 polish ✅ shipped 2026-12-10

Pareto visualization, interaction/sensitivity views for monitor responses, iteration
history view, full CSV/JSON export, docs.

**Shipped 2026-12-10** (commits `bef6c00`..`7364765`, pushed to org/main):

- **Correlations page** — pairwise-complete Pearson matrix with diagonal distribution
  plots, flipped color scale (Chris's mockup-1 feedback).
- **Response profiles page** — candidate × response table + per-response detail grids
  (predicted ± interval, target band, training boxplot); enabled for every response
  regardless of role.
- **Pareto front page** — direction-aware dominance rings (↑/↓/◎ target semantics);
  rings only for 3+ objectives, connecting line for the exactly-2-D directional case.
- **Sensitivity page** — Spearman ρ (continuous/ordinal) / correlation-ratio η
  (unordered categorical) bars per response + GP interaction surface over two
  user-picked continuous axes.
- **Iterations page** — full iteration-record table + CV R² trajectory line chart;
  `cv_r2` persisted per iteration record (NaN → None; FormulaModel records 1.0).
- **Export** — `formulab study export NAME --format json|csv --out FILE`; JSON =
  lossless bundle, CSV = flat runs table that round-trips through `results ingest`
  (NFR-3 satisfied).
- **Docs sweep** — README (web app section, export row, 464 tests), PRD v5,
  algorithm.md Stage 8. Mockups archived in `docs/mockups/`.

## Known issues / tech debt

- pyright pandas-stub noise in benchmark scripts (CI = ruff + pytest; ignore)
- ~~`model.py` cv_report fold logic (`n // 5 or 2`) is odd~~ — resolved 2026-12-08:
  it was a real bug for 5–9 training runs (1 is truthy → `KFold(n_splits=1)` raises);
  fixed to `max(2, n // 5)` in all three implementations (`b212ca8`, regression test
  `cc31404`)
- Benchmark protocol caveat (oracle saturation) must be quoted wherever results are cited
- ~~README status section stale (said M1; updated with this plan)~~ — resolved
  2026-12-08: README rewritten (algorithm overview + flow charts, file structure,
  module map, doc links); full algorithm reference now in docs/algorithm.md
- **Sobol pool + categorical predictors alias** (Phase 4.5): round-robin categorical
  assignment (`levels[i % len(levels)]`) correlates with the Sobol row structure on
  energy_efficiency (categoricals + 2 correlated responses), regressing the gap from
  15.65% → 25.10%. uniform stays default; fix = stratified/shuffled categorical draw
  or Sobol only over continuous dims with independent categorical assignment. Tracked
  as a later hardening candidate; the opt-in sobol path is documented as best for
  continuous-box problems (auto_mpg, wine_white) only.
