# PRD: FormuLab — Bayesian Optimization Platform for Lab Formulations

**Status:** Draft v1 (M0) · **Owner:** Chris · **Date:** 2026-10-06

## 1. Problem Statement

Formulation work at the lab is iterative and expensive: each run consumes ~15 tunable
inputs (component levels, process parameters) and yields ~10 measured responses.
Iteration today is manual/heuristic. With only 25–30 runs available to start — and a
target of converging on a final optimized formulation by roughly 45–50 total runs —
every experiment must be chosen deliberately.

FormuLab is an internal platform that learns from each batch of results and recommends
the **next set of candidate formulas**, split into:

- **Optimal candidates** — exploitation: where the model says the best formulation is.
- **Exploratory candidates** — exploration: where the model is least certain, so later
  recommendations are trustworthy.

## 2. Goals

| # | Goal |
|---|------|
| G1 | Ingest small datasets (n ≈ 25–30 at start) with ~15 predictors and ~10 responses. |
| G2 | Fit a probabilistic surrogate appropriate for the small-data regime (Gaussian processes). |
| G3 | On request, generate a batch of candidate formulas: K optimal + M exploratory, each with predicted response values ± uncertainty. |
| G4 | Multi-response optimization with mixed directions (maximize / minimize / target-with-band) and user-set importance weights. |
| G5 | Formulation constraints — box bounds plus simplex groups (components summing to 100%). |
| G6 | Round candidates to lab-practical precision; export as CSV for the lab bench. |
| G7 | Record results back into the study and iterate, with a full audit trail of model → recommendation → outcome. |
| G8 | Surface convergence signals so the user knows when ~45–50 runs is "enough." |

### Non-goals (v1)

- Real-time/online optimization or closed-loop lab control (LIMS integration).
- Multi-user RBAC, SSO, team permissions.
- High-dimensional (>30 predictors) or large-n regimes — the engine targets n < 200, d ≤ ~25.
- Categorical predictors (v2 candidate; see Open Questions Q2).

## 3. Users & Workflow

**Primary user:** formulation scientist/engineer at a laptop.
**Secondary user:** lab tech who receives the candidate CSV and returns results.

Workflow loop:

1. **Create study** — define predictors (name, bounds, units) and responses (direction, target band, importance weight).
2. **Import initial data** — 25–30 runs via CSV or manual entry; validation report flags missing/out-of-bounds values.
3. **Request candidates** — "give me 4 optimal + 2 exploratory" → ranked table with predicted responses ± CI and a rationale tag per candidate.
4. **Export to lab** — CSV at the configured rounding precision (e.g., 0.1% increments).
5. **Enter results** — match returned runs by run ID; failed runs flagged with reason, excluded from training but kept in history.
6. **Repeat** until convergence signals indicate the optimum is stable.

## 4. Functional Requirements

| ID | Requirement |
|----|-------------|
| FR-1 | Study management: create / rename / archive studies; each study has isolated data, models, and iteration history. |
| FR-2 | Predictor spec: continuous with [min, max] + units; optional simplex group (members sum to 100%). |
| FR-3 | Response spec: direction ∈ {maximize, minimize, target}; target value ± acceptable band; importance weight 0–1; units. |
| FR-4 | Data entry: CSV import with validation report; manual row edit; run status (pending / completed / failed + reason). |
| FR-5 | Modeling: GP per response (independent by default); input/output standardization; Matérn-5/2 kernel + noise model; cross-validation score reported per fit. |
| FR-6 | Optimal candidates: multi-objective acquisition over user-weighted objectives; batch size K configurable (default 3–4). |
| FR-7 | Exploratory candidates: uncertainty-driven selection (high-β UCB) with a minimum-distance penalty to existing runs so exploration doesn't cluster on known points; batch size M configurable (default 1–2). |
| FR-8 | Candidate output: exact values rounded to configured increment, predicted response ± CI per response, acquisition score, type tag (optimal/exploratory); CSV export. |
| FR-9 | Results ingestion: match candidates → results by run ID; failed runs excluded from training, retained in history. |
| FR-10 | Convergence dashboard: best observed + predicted improvement per iteration, Pareto front snapshots, prediction-interval width at the current optimum, stability flag when the front is unchanged for N consecutive iterations. |
| FR-11 | Reproducibility: global seed control; every model fit and candidate batch stored with version number + config hash. |

## 5. Technical Approach

**Stack:** Python 3.11+ · FastAPI backend · SQLite storage · server-rendered UI (Jinja2)
with lightweight JS charts — no Node build chain for v1.

- **Surrogate model.** BoTorch/GPyTorch GPs on CPU (trivial compute at this scale).
  Independent GP per response in v1 — robust with n ≈ 30 and 10 outputs; multi-task
  variant later if responses prove strongly correlated.
- **Acquisition functions.**
  - Optimal batches: qNEHVI (Monte Carlo) over normalized, weighted objectives;
    scalarized weighted-EI as the v1 default with qNEHVI available as an option
    (reference-point sensitivity on tiny data is a known risk — see R2).
  - Exploratory batches: UCB with high β + minimum-distance penalty to observed runs.
  - Fallback: greedy Kriging-believer batch construction if MC sampling misbehaves at very small n.
- **Simplex handling.** Simplex groups reparameterized (Dirichlet transform / projection)
  so candidates satisfy sum = 100% exactly before rounding; a post-rounding correction
  keeps the sum exact at lab precision.
- **Rounding.** Configurable increment per predictor (default 0.1). Candidates are rounded,
  projected back onto constraints, re-evaluated under the model, and reported with both
  raw and rounded predictions. Duplicate-of-existing-run check warns before export.
- **Testing.** pytest, TDD throughout; property tests for constraint satisfaction
  (simplex sums, bounds) and determinism under fixed seed.

## 6. Non-functional Requirements

| ID | Requirement |
|----|-------------|
| NFR-1 | Deterministic given a seed: same data + config → identical candidates. |
| NFR-2 | Fit + batch generation < 5 s on laptop CPU at target scale (n ≤ 200, d = 15, m = 10). |
| NFR-3 | No lock-in: full study export as CSV/JSON; import from plain CSV. |
| NFR-4 | Audit trail: immutable iteration log (model version, config hash, candidates, outcomes). |

## 7. Milestones

| Milestone | Scope | Status |
|-----------|-------|--------|
| M0 | Repo scaffold, packaging, PRD, CI stub | ✅ this commit |
| M1 | Core engine + CLI: data schema, CSV import/validation, GP fit, single-objective EI batch generation (TDD) | next |
| M2 | Multi-response: weighted multi-objective optimal batches + exploratory batches, targets/bands/directions, simplex constraint, rounding, candidate export | — |
| M3 | Web UI: study setup wizard, data table with validation, "request candidates" panel, results entry, convergence dashboard | — |
| M4 | Polish: Pareto visualization, iteration history view, full CSV/JSON export, docs | — |

## 8. Open Questions (need input)

- **Q1.** Do the ~15 predictors include formulation components that must sum to 100%?
  (Assumed yes for v1 design; if not, the constraint machinery simplifies.)
- **Q2.** Any categorical predictors (supplier, equipment, operator)? v1 assumes all continuous.
- **Q3.** Response mix: how many maximize vs minimize vs target-with-band? Any hard
  pass/fail constraints on responses (e.g., "must be ≥ X to ship")? Hard constraints
  change the acquisition design.
- **Q4.** UI preference: server-rendered web app from M1 (recommended) vs CLI-only for
  M1–M2 with the web UI arriving at M3?
- **Q5.** Deployment target: local laptop only, or a small shared server for the team?

## 9. Risks

| # | Risk | Mitigation |
|---|------|------------|
| R1 | Small n + 10 responses → per-response overfitting | Independent GPs with sensible priors, CV score reporting, exploratory candidates that target model uncertainty |
| R2 | qNEHVI reference-point sensitivity on tiny data | Normalized objectives; weighted scalarization as v1 default, qNEHVI optional |
| R3 | Lab rounding moves a candidate off the predicted optimum | Post-rounding re-evaluation; report raw and rounded predictions side by side |
