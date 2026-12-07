# FormuLab — Next Phases Plan

**Date:** 2026-12-05 · **Owner:** Chris · **Baseline:** M2 complete + M2.5 benchmarks (this session)

## Where we are

| Milestone | Scope | Status |
|-----------|-------|--------|
| M0–M2 | Engine + CLI: specs, CSV import, GP surrogates, EI/desirability acquisition, constraints, rounding, exploration | ✅ done (94 tests, CI green) |
| M2.5 | Benchmark harness on public data + first performance stats | ✅ done this session |
| Phase 2 | NFR-2 performance: CV kernel reuse, parallel fits, optimizer knobs | ✅ closed 2026-12-07 — NFR-2 relaxed to regression guard (quality over speed) |
| M3 | Model ensembles (kernel ensemble + Bayesian RF) | — planned |
| M4 | Web UI (FastAPI + Jinja2) | — planned |
| M5 | Polish (Pareto viz, sensitivity, export, docs) | — planned |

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

### Phase 3 — M3 model ensembles

PRD scope: kernel-ensemble GPs per response (Matérn-5/2, Matérn-3/2, RBF) + Bayesian
random forest second opinion; disagreement-inflated uncertainty; exploratory batches use
max-across-models uncertainty; per-model predictions reported side by side.

- [ ] `model.py`: ensemble wrapper — mean = weighted average, std² = mean std² + λ·variance-across-models (λ configurable)
- [ ] RF second opinion: sklearn RandomForest per-tree variance as uncertainty proxy (document the proxy nature)
- [ ] `candidates.py`: explore path uses max-across-models uncertainty; CLI `--model gp|ensemble|ensemble+rf`
- [ ] Benchmark comparison vs M2.5 baseline: does ensemble fix the negative CV R² on wine/concrete? Does it beat random on energy_efficiency seed variance?
- [ ] Acceptance: ensemble ≥ single GP on benchmark gaps or CV R² at equal wall time; TDD throughout

### Phase 4 — Study persistence & iteration loop (FR-1, FR-10, FR-11, FR-12, NFR-4)

Gap identified in review: the CLI is stateless per invocation; the PRD workflow loop
(create → import → request → export → ingest → repeat → convergence) has no owner yet.
This is the prerequisite for M4 — the web UI sits on the store, not the other way around.

- [ ] File-based study store: `~/.formulab/studies/<name>/` (spec JSON, runs CSV/JSONL, immutable iteration JSONL log)
- [ ] CLI: `formulab study create|list|show|archive`, `formulab results ingest` (match by run_id; failed runs excluded from training, kept in history)
- [ ] Convergence signals (FR-11/G8): best observed + predicted improvement per iteration, stability flag when front unchanged N iterations
- [ ] Audit trail (NFR-4): every fit/batch logged with version + config hash + seed
- [ ] Acceptance: full workflow loop runnable end-to-end from CLI; benchmark harness drives the loop (not just single-shot optimize)

### Phase 5 — M4 web UI

FastAPI + Jinja2 localhost app on the Phase 4 store: setup wizard, data table with
validation, request-candidates panel, results entry, convergence dashboard. Decide
SQLite-vs-file-store here (PRD says SQLite when the web UI lands; Phase 4's store
design should keep the swap cheap).

### Phase 6 — M5 polish

Pareto visualization, interaction/sensitivity views for monitor responses, iteration
history view, full CSV/JSON export, docs.

## Known issues / tech debt

- pyright pandas-stub noise in benchmark scripts (CI = ruff + pytest; ignore)
- `model.py` cv_report fold logic (`n // 5 or 2`) is odd — revisit with M3 ensemble CV
- Benchmark protocol caveat (oracle saturation) must be quoted wherever results are cited
- README status section stale (said M1; updated with this plan)
