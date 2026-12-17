# PRD: FormuLab — Bayesian Optimization Platform for Lab Formulations

**Status:** Draft v5 (Phase 5 / M5 complete — web UI + polish shipped 2026-12-10) · **Owner:** Chris · **Updated:** 2026-12-10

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
- Multi-user concurrent access — single computer at a time by design.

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
| FR-1 | Study management: create / rename / archive / delete studies; each study has isolated data, models, and iteration history. Archived studies leave the app's study dropdown by default (revealed via a sidebar toggle). |
| FR-2 | Predictor spec: continuous with [min, max] + units; **categorical** with an explicit level list (optional `ordered` flag for ordinal levels, e.g., low/med/high); optional **bounded-sum group** — members sum to at most a configured cap (e.g., 100% − fixed unmodeled portion of the formula); the remainder is a constant offset outside the model. Sum groups contain continuous members only. |
| FR-3 | Response spec: direction ∈ {maximize, minimize, target}; target value ± acceptable band; importance weight; role ∈ {optimize, monitor} — monitor responses are fit and reported (interaction tracking) but excluded from acquisition. |
| FR-4 | Data entry: CSV import with validation report; manual row edit; run status (pending / completed / failed + reason). |
| FR-5 | Modeling: GP per response (independent by default); input/output standardization; Matérn-5/2 kernel + noise model; cross-validation score reported per fit. |
| FR-6 | Optimal candidates: multi-objective acquisition over user-weighted objectives; batch size K configurable (default 3–4). |
| FR-7 | Exploratory candidates: uncertainty-driven selection (high-β UCB) with a minimum-distance penalty to existing runs so exploration doesn't cluster on known points; batch size M configurable (default 1–2). |
| FR-8 | Hard constraint profiles: named sets of optional constraints applied per candidate request — input-side (predictor or group ≤/≥ x%) and output-side (predicted response ≥/≤ x%, e.g., environmental KPI floor); inactive by default; infeasible candidates rejected during search; active set recorded with each batch. |
| FR-9 | Candidate output: exact values rounded to configured increment, predicted response ± CI per response, acquisition score, type tag (optimal/exploratory), constraint-satisfaction check; CSV export. |
| FR-10 | Results ingestion: match candidates → results by run ID; failed runs excluded from training, retained in history. |
| FR-11 | Convergence dashboard: best observed + predicted improvement per iteration, Pareto front snapshots, prediction-interval width at the current optimum, stability flag when the front is unchanged for N consecutive iterations. |
| FR-12 | Reproducibility: global seed control; every model fit and candidate batch stored with version number + config hash. |

## 5. Technical Approach

**Stack:** Python 3.11+ · CLI-first through M3, Streamlit web UI at M4 (user decision
2026-12-08, replacing the planned FastAPI + Jinja2) · file-based study
store (JSON/CSV, human-readable; SQLite swap remains cheap if ever needed).

- **Surrogate model.** scikit-learn `GaussianProcessRegressor` per response on CPU —
  deterministic, no heavy dependencies at this scale (n < 200, d ≤ ~25). Independent GP per
  response in v1; multi-task variant later if responses prove strongly correlated. BoTorch is
  kept as an optional extra for qNEHVI experiments.
- **Acquisition functions.** (as implemented in M2)
  - Single objective: greedy Kriging-believer EI against the best of observed values and
    previously picked predicted means.
  - Multi-objective optimal batches: weighted composite desirability (Derringer–Suich) over
    predicted means — linear normalization for maximize/minimize, band desirability for
    target responses; picks spread via a neighborhood mask so the batch covers regions
    instead of stacking on one point. qNEHVI remains an optional experiment (R2).
  - Exploratory batches: max normalized predictive std across objectives, combined with a
    capped distance-to-nearest-observation term — pure GP-UCB is overconfident in data gaps
    at small n (large learned length scale), so sparsity itself counts as exploration-worthy.
  - Weights are per-request (`--weights`); monitor-role responses are fit and reported but
    excluded from acquisition.
- **Categorical predictors.** Unordered levels one-hot encoded for the GP; `ordered` levels mapped to 0..k−1. Candidate generation draws categorical values from the level set (uniform in sampling pools); no rounding applies. Levels never observed in training are flagged as high-risk candidates rather than silently extrapolated.
- **Bounded-sum groups.** Group members sampled by splitting a random total S ∈ [0, cap]
  with Dirichlet(1) proportions (rejection on per-predictor bounds), so candidates satisfy
  Σ ≤ cap exactly before rounding; post-rounding correction keeps the sum within cap at lab
  precision.
- **Rounding.** Configurable increment per predictor (`--rounding`). The candidate pool is
  snapped to lab increments *before* scoring — sum-group caps are repaired by stepping down
  the member with most headroom one increment at a time — so every reported prediction is
  already evaluated at the bench-realizable point. Grid collisions collapse; if the grid
  leaves fewer distinct feasible points than requested, generation fails loudly.
- **Testing.** pytest, TDD throughout; property tests for constraint satisfaction
  (simplex sums, bounds) and determinism under fixed seed.

## 6. Non-functional Requirements

| ID | Requirement |
|----|-------------|
| NFR-1 | Deterministic given a seed: same data + config → identical candidates. |
| NFR-2 | Fit + batch generation at target scale (n ≤ 200, d = 15, m = 10) stays within a regression guard: mean < 30 s/round. **Relaxed from < 5 s on 2026-12-07** — quality over speed; physical experiments dominate turnaround (§8). |
| NFR-3 | No lock-in: full study export as CSV/JSON; import from plain CSV. **Delivered 2026-12-10** — `formulab study export NAME --format json\|csv --out FILE`; JSON = lossless bundle, CSV = flat runs table that re-ingests. |
| NFR-4 | Audit trail: immutable iteration log (model version, config hash, candidates, outcomes). |

## 7. Milestones

| Milestone | Scope | Status |
|-----------|-------|--------|
| M0 | Repo scaffold, packaging, PRD, CI stub | ✅ this commit |
| M1 | Core engine + CLI: study spec (predictors, bounded-sum groups, responses with direction/role), CSV import/validation, GP fit with CV report, single-objective EI candidate batches respecting box + sum constraints (TDD) | ✅ done 2026-10-06 |
| M2 | Multi-response: weighted objectives, target-band desirability, monitor role, categorical predictors (one-hot/ordinal encoding, level-set sampling), hard constraint profiles (input + predicted output), exploratory UCB batches, rounding to lab increments with post-rounding re-evaluation, candidate CSV export | ✅ done 2026-10-07 |
| M2.5 | Benchmark harness on public UCI data: reproducible acquisition, simulated lab loop (k-NN oracle), formulab-vs-random performance stats; direction-handling bug fixes | ✅ done 2026-12-05 |
| M3 | Model ensembles: kernel-ensemble GPs per response (Matérn-5/2, Matérn-3/2, RBF) + Bayesian random forest second opinion; disagreement-inflated uncertainty; exploratory batches use max-across-models uncertainty; per-model predictions reported side by side | ✅ done 2026-12-07 — opt-in `--model gp\|ensemble\|ensemble+rf`; gp stays default (benchmarks: ensemble never wins gap-to-optimum, +0.03–0.05 CV R² on 5/6, degrades wine_red) |
| M3.5 | Study persistence & iteration loop: file-based study store (FR-1), results ingestion by run id (FR-10), convergence signals (FR-11/G8), audit trail with version + config hash (FR-12/NFR-4); benchmark harness drives the persisted loop | ✅ done 2026-12-07 |
| M4 | Web UI: study setup wizard, data table with validation, "request candidates" panel, results entry, convergence dashboard (localhost app, single machine) | ✅ shipped 2026-12-08 — Streamlit (`src/formulab/webapp.py`, `streamlit>=1.32` extra), replacing the planned FastAPI + Jinja2 stack; pure UI layer over the CLI engine seam + file store, so web UI and CLI stay interchangeable. Iteration 2 (2026-12-08): Workflow splash landing page, seed-data page (`store.seed_csv`), help tooltips on all inputs |
| M5 | Polish: Pareto visualization, interaction/sensitivity views for monitor responses, iteration history view, full CSV/JSON export, docs + **input/output correlation matrix with diagonal distribution plots** (Chris 2026-12-09) + **response-profile view for formula responses** (formula text, predicted output ± interval, target band, training-data boxplot; mockup in docs/mockups/) | ✅ shipped 2026-12-10 — correlation matrix (flipped color scale per Chris), response-profile view (all responses, not just formula), Pareto front (direction-aware dominance rings), Sensitivity page (Spearman ρ / correlation-ratio η bars + GP interaction surface, free-pick axes, all responses regardless of role), Iterations page (records table + CV R² trajectory; `cv_r2` persisted per iteration record), `formulab study export` (JSON lossless bundle / CSV flat runs table, NFR-3). Mockups in docs/mockups/ |
| Correlations v2 (Chris 2026-12-16) | Correlations page redesign for the foaming work tests: understand which predictors — and more importantly, which **combinations** — most heavily influence the foaming responses. Mockups approved 2026-12-16 | ✅ shipped 2026-12-16 — (1) **Predictor covariance**: native `st.dataframe` Pearson-r table with per-cell significance stars (two-sided t-transform, pairwise-complete n) + hierarchical-clustering toggle (`corr-cluster`); (2) **Response ↔ response** table; (3) **Predictor ↔ response** table (Spearman ρ for continuous/ordinal rows, correlation-ratio η for unordered nominals, one-way ANOVA F-test stars); (4) **Influence on responses**: one faceted panel per response, signed dependence bars on a shared −1..+1 scale; (5) **Interaction pairs**: response selector (`corr-interaction-response`) → top-12 predictor-pair leaderboard ranked by ΔR² of the xᵢ·xⱼ product term over a main-effects OLS model, plus a **coherence** column (Chris follow-up 2026-12-16): fraction of responses whose own top-12 leaderboard contains the pair — mechanism-vs-noise discriminator (a real interaction lights up across related responses; an isolated spike is the noise signature); constant/all-NaN responses are excluded from the denominator. Unordered nominals excluded from correlation products; ordinal levels encode 0..k−1; blue = positive / red = negative kept per Chris. Mockups: docs/mockups/correlations_v2_mockup{1,2,3}_*.png |
| Response profiles round (Chris 2026-12-16) | Response profiles page: all-generations view + generation/kind filters; coherence band coloring; cluster wash; threshold caption | ✅ shipped 2026-12-16 — (1) **All-generations view**: `CandidateProfile.generation` sourced from the persisted iteration audit trail (0 = legacy records); `all_candidate_profiles()` flattens every generation oldest-first; summary table gains a `generation` column; multiselect filters `resp-profile-gen-filter` / `resp-profile-kind-filter` (default all-selected). (2) **Coherence band coloring** on the interaction-pairs leaderboard: green round(c·n)≥5 / yellow ==4 / red ≤3 informative responses, neutral when n=0 — ladder grounded in the exact Binomial(17, 12/253) null (simulation-verified, n-invariant); display stays fraction k/17. (3) **Cluster wash**: neutral-gray background wash on cross-cluster cells so hierarchical block structure reads at a glance. (4) Threshold caption explaining the coherence ladder. |
| UI/UX overhaul P0–P5 — v1 MVP (Chris 2026-12-17) | Dense-dashboard theme, grouped edgeless nav, analysis consolidation, loop progress strip, Overview rebuild. Branch `uiux/overhaul` | ✅ shipped + merged to main `588ac59`, tagged **v1.0.0** (v1 MVP), commits `51efe74`/`4eb13d7`/`00b3663`/`45e9d14`/`fdc1eda`/`968f688`/`7857db9` — (1) **P0 theme**: blue primary #1D4ED8, Inter font, compact padding, dual-mode light/dark; (2) **P1 nav**: grouped sidebar (STUDY/LOOP/ANALYSIS), edgeless `type="tertiary"` buttons, active page outlined (`type="secondary"`), Material Symbols icons, per-page help tooltips; left-justified button text via injected CSS; study selector + Archive|Delete hoisted to pane top; (3) **P2**: nav 12 → 9 items — Correlations/Response profiles/Pareto front/Sensitivity folded into one **Analyze** page (`st.tabs`, content verbatim, cell coloration preserved); app-wide **loop progress strip** (Setup → Seed data → Request candidates → Ingest results → Analyze) derived from study state + convergence stability, badge-colored (green ✓ done / blue current / gray upcoming); (4) **P3 Overview rebuild**: setup summary cards (Predictors / Responses / Sparsity / Constraints) + hero insight cards (top |ρ| correlation pairs, top ΔR² interaction pairs + coherence, missingness/Tukey-outlier data insights) — reuses viz.py, no new math; (5) **P4 Request flow**: persistent constraint-profile JSON upload (`studies/<name>/constraints.json` — sticks until changed or cleared, applied to every subsequent request), batch controls form-batched (one submit → one rerun; sparsity override kept outside the form — form batching freezes dependent `disabled` state), `st.status` fit narration + completion toast; (6) **P5 checks**: sentence-case audit clean, pixel-QA sweep (9 pages + 4 Analyze tabs, 0 exceptions, coloration intact), README/docs sweep. Suite 565 passed ×3 runs. |
| Model performance panel (Chris 2026-12-17) | Per-response latest CV R² + trend, threshold bands, ARD length-scale relevance — enhancement-list item Chris un-deferred same day | ✅ shipped 2026-12-17 — RED `38fbd2b` → GREEN `590ffcf`, suite 565 → 577: 5th **Analyze** tab ("Model performance"). viz: `model_performance_frame` (latest CV R² per response from the iteration audit trail, Δ vs previous, green ≥ 0.8 / yellow 0.5–0.8 / red < 0.5 bands — the correlation-table convention), `ard_relevance_frame` (fitted thetas → inverse-length-scale relevance shares per response + at-bound flags; composite-kernel theta layout [log(const), log(ls×d), log(noise)] validated, ValueError on mismatch), `band_cell_css`; webapp: `_tab_model_performance` + `_latest_theta_map` (newest-first scan; RF-only mixes get a graceful caption). No new persistence — the FR-12 theta audit trail already carries every fitted GP theta. |
| Analyze chart width fix (Chris 2026-12-17) | Chris: "the response charts are too wide and make this main area horizontally scrollable — let's pull those a little tighter so that we don't need to horizontally scroll to see the whole chart" | ✅ shipped 2026-12-17 (`5dbce6c`) — root cause: nested-composition vega charts under `width="stretch"` force containerWidth per facet → svg = container + 54px. Fix: bounded explicit `_CHART_WIDTH = 700` on every nested panel (viz.py) + `width="content"` at both webapp call sites. Live QA: response chart 801px / influence chart 780px, zero horizontal overflow. Suite 577 → 580. |
| Request page redesign — Option B grouped cards (Chris 2026-12-17) | Chris: "Most of the request candidates page options are too wide — let's find a better way to lay these out so that it's nicer to look at and there's not as much scrolling needed to set them all"; three layout mockups presented (A column grid / B grouped cards / C essentials-first), Chris: "I like option B the best. Let's go ahead with this design" | ✅ shipped 2026-12-17 — 2×2 bordered-card grid: **Batch shape** (n / seed / exploratory + sparsity-posture caption) · **Model & target** (surrogate / target / exploratory sparsity + formula caption) · **Constraints** (profile uploader + saved-profile caption/clear + constraints & rounding textareas) · **Advanced** (sparsity override + budget, weight overrides, cold start) + full-width primary Generate button. `st.form` removed — form batching froze the sparsity-budget dependent `disabled` state; all widget keys/defaults/help tooltips unchanged, pinned by mutation-checked characterization test `test_request_page_widget_inventory`. Live QA: batch generation end-to-end, zero overflow. Mockup: docs/mockups/uiux_request_B_grouped_cards.png. Suite 580 → 581. |
| Overview legibility + nav regrouping (Chris 2026-12-17) | Chris: "Let's move the overview to the study section, it's not really analysis, it's really about the study" + constraint inputs "should [be shown] to overview and to the request candidates page for legibility" | ✅ shipped 2026-12-17 — Overview moved ANALYSIS → **STUDY** nav group (ANALYSIS is now Analyze-only); Overview gains a **Constraints** section: saved-profile caption + "View profile JSON" expander (empty state points to Request candidates). Request side already covered by the Option B Constraints card. Pinned by `test_nav_groups_place_overview_under_study` + `test_overview_shows_saved_constraint_profile` (both RED-first). Suite 581 → 583. |
| Response profiles layout — two-column charts + filter row (Chris 2026-12-17) | Chris: "There are a lot of responses in my studies so the stacked charts need a lot of scrolling to look at. I'd like them to be in two columns" + "make the filters in this page easier to look at, maybe have these 3 side by side" | ✅ shipped 2026-12-17 — (1) **Two-column response charts**: 3+ responses split into two side-by-side bounded vconcat columns (first half left, second half right; odd counts give the left the extra) so vertical scrolling halves; `response_profile_chart()` gains `responses=` subset + `width=` params; `_TWO_COL_CHART_WIDTH` = 280 px plot width keeps both columns inside a 1280 px viewport with no horizontal scroll (verified 1280 + 1600). (2) **Filter row**: Generations / Candidate kinds / Candidate share one `st.columns(3)` row (same widget keys — purely layout); the "Show input (predictor) columns" toggle stays directly above the table it controls (Chris). Mockups: `docs/mockups/uiux_response_profiles_1_two_column_charts.png`, `uiux_response_profiles_2_filters_row.png`. |
| Response profiles chart width — responsive two-column (Chris 2026-12-17) | Chris: "Can we make these a little wider so they take the same width (total between the two charts side by side) of the table?" | ✅ shipped 2026-12-17 — two-column response charts switch from fixed 280 px strips to **responsive mode**: `response_profile_chart(width=None)` omits strip widths and sets top-level `autosize: fit-x`, and the page renders them `width="stretch"` — each column's total SVG width (plot area + axis decorations) equals its container, so the two side by side sum to the same width as the stretch dataframe above (no horizontal scroll at any window size). Contract test pins the mode; dead `_TWO_COL_CHART_WIDTH` removed. Root cause of the earlier "stretch blanks the charts" scare: headless-QA artifact — hidden pages never fire ResizeObserver, so Streamlit's stretch render gate (measured width > 0) never passes; real browsers unaffected. |
| Model performance panel — None CV R² crash fix (Chris 2026-12-17) | Chris hit `TypeError: float() argument must be a string or a real number, not 'NoneType'` on the analyze page (model performance tab) after pulling the latest main. | ✅ fixed — root cause: the CLI writes `None` into the iteration history's `cv_r2` map for responses whose CV R² is NaN (fewer than 4 training rows; intentional, "JSON cleanliness"), but `model_performance_frame` did `float(value)` unguarded. Fix: skip `None` entries (they simply contribute no observation; a response with no usable CV R² gets no row, per the documented contract). Two regression tests pin it (mixed None/float maps; all-None maps → empty frame). QA seed data never contained None entries, which is why the suite missed it. |
| Response profiles aesthetics (Chris 2026-12-16) | Response profiles strip-chart aesthetics: hover ergonomics + mark polish | ✅ shipped 2026-12-16 — (1) **Targets underneath everything** in the z-order: target centre is now a **point** (was a rule whose x-only encoding drew a bar from the axis origin), target band fill more transparent (opacity 0.2 → 0.1). (2) **Training box widened** to 28 px (`size` knob on the boxplot mark, verified px 1:1). (3) **Whisker caps**: tick marks at the Tukey whisker ends (`_tukey_whisker_ends`) so whisker extents are easy to find. (4) **Predicted items on top**: predicted point fully opaque (opacity 1.0), 95% CI rule bolded (opacity 0.4 → 0.9 — Chris's "around 10%" read as ~10% transparency; one-word flip if he meant faint). Layer order per strip, bottom→top: target band, target point, training box + caps + hover overlay, CI rule, predicted point. |
| Clustering fix + chart iteration 2 (Chris 2026-12-16) | Chris: clustering formatting didn't work — toggling it ON made cell coloring disappear and showed no cluster membership; plus a second chart-iteration round on the response profiles strip chart | ✅ shipped 2026-12-16 — (1) **Clustering fix**: the gray cross-cluster wash buried the sign coloring (pixel probes: 47k gray px vs 1.4k red with wash ON) — wash removed; cluster identity now rides on the **diagonal**: each predictor's diagonal cell carries a categorical cluster color (7-color palette). streamlit 1.68's dataframe canvas renders only body-cell background-colors — header CSS and cell borders are dropped (0-px pixel probes) — so the diagonal is the only identity channel the platform paints. (2) **Chart iteration 2**: points 2× diameter (size 60 → 240 px², Altair `size` is area), whisker lines 2 → 4 px (boxplot `rule={"strokeWidth": 4}`) so they show behind the red CI bar, CI rule 6 → 3 px so it covers less of the strip. |
| Chart iteration 3: points-last z-order (Chris 2026-12-16) | Chris: couldn't hover the target points to see their tooltip when the prediction interval overlapped them — all points must be the last layer | ✅ shipped 2026-12-16 — per-strip layer order is now: target band, training box + whisker caps + hover overlay, 95% CI rule, **then all points** (target centre point, predicted point on top). No mark can overlap a point and block its hover tooltip. Z-order tests updated to pin the points-last invariant on every strip. |
| Backlog (proposed 2026-12-08) | **Per-study landscape probe:** measure the user's study's internal landscape (GP fit quality, predictor–response correlation structure, ruggedness) on their own data and recommend pool/acquisition settings per study. Motivated by the 288-run MO grid: no problem-*shape* statistic predicts which search strategy wins — same-shape datasets give opposite verdicts (see docs/plans/2026-12-08-mo-suite-expansion.md). Sketch: docs/plans/2026-12-05-next-phases.md §Phase 5.5 | — proposed |
| Backlog (proposed 2026-12-08) | **Sparse proposals — sparsity budget:** cap how many predictors may be "active" (≠ their off-value) per proposed point. Off-values default to min (continuous) / first level (categorical), with per-predictor overrides. Exploratory points optionally follow the same budget (Chris 2026-12-08). | ✅ shipped 2026-12-09 (functionality + UI); **2026-12-09 redesign (Chris): proposal-only** — the budget constrains proposed points, observed runs are never rejected at ingest |
| Backlog (proposed 2026-12-08) | **Computed (formula) responses:** a response defined by an arithmetic expression over continuous predictors (e.g. cost = Σ cᵢ·xᵢ; minimize cost while maximizing performance). Evaluated exactly at each candidate — no GP, no uncertainty — and entering acquisition as an exact direction. Continuous predictors only in v1 (Chris 2026-12-08). | ✅ shipped 2026-12-09 (CLI/engine; spec JSON `formula` key per response) |
| Backlog (proposed 2026-12-08) | **Cardinality group constraints:** named predictor subsets bounded by at-most / at-least / exactly-N active members (≤2 of 4, ≥3 of 5, =1 of 3). "Active" = value ≠ off-value. Unifies with the sparsity budget, which is the special case ≤k over all predictors — one mechanism, two syntaxes. Multiple groups per study, conjunctive semantics (all must hold simultaneously); membership may overlap across groups; jointly-infeasible combinations are rejected at spec validation, not discovered by a hanging sampler. | ✅ shipped 2026-12-09 (functionality + UI); **2026-12-09 redesign (Chris): proposal-only** — groups + sum-group caps shape proposed points only; observed runs record silently, no ingest gate |
| Backlog (proposed 2026-12-08) | **Sparsity exploration across the loop:** the right budget/combination is found empirically, not guessed — multi-budget batches (propose points at several sparsity levels per request) plus an observed-performance-by-budget view. A one-shot predicted-objective sweep over k cannot identify the sparsest good k (the dense feasible set dominates the sparse one, so predictions always favor more active predictors), so exploration must run through real outcomes. | — proposed |

## 8. Decisions & Open Questions

**Resolved (Chris, 2026-10-06):**

- Predictors sum to **less than** 100% — there is a fixed portion of the formula that is not
  modeled → bounded-sum groups with cap = 100% − fixed portion (not strict simplex).
- All three response directions supported per-response; responses can also be **monitor-only**
  (fit + reported for interaction tracking, excluded from acquisition).
- Hard constraints: yes — optional per-request constraint profiles on inputs and predicted
  outputs (e.g., group ≤ x%, environmental KPI ≥ x%); not active on every optimization.
- Ensembles are their own milestone (M3); web UI at M4; CLI covers M1–M3.
- Categorical predictors in scope (v1): supplier/equipment/operator-style factors with explicit level lists; one-hot encoding for unordered levels, ordinal mapping when flagged ordered.
- Deployment: single computer at a time — local install only, no server or multi-user concerns; file-based study store is sufficient.

**Resolved (Chris, 2026-12-07):**

- **NFR-2 relaxed — quality over speed.** In lab-in-the-loop formulation work the physical
  experiments (hours–days) dominate turnaround, so per-round compute latency is not a product
  requirement; it is kept only as a regression tripwire (gate test: mean < 30 s at target
  scale). Anisotropic ARD Matérn-5/2 stays the default surrogate; an isotropic length-scale
  mode (`fit_response_models(..., isotropic=True)`) is the opt-in fast path. The Phase 2
  performance work landed regardless: target-scale round time 99 s → ~17 s (default
  restarts=3) / ~8 s (restarts=0), via CV fold kernel reuse, parallel per-response fits
  (joblib), and optimizer knobs.
- **Phase 4 (study persistence) ships as a file-based store**, per the already-resolved
  "file-based study store is sufficient" deployment decision. Studies live under
  `FORMULAB_HOME` (default `~/.formulab`): per-study `spec.json`, `status.json`,
  append-only `runs.jsonl` (effective view = last-wins per run_id, full history kept for
  the NFR-4 audit trail), and append-only `iterations.jsonl` (model version + config
  hash + seed + candidates + outcomes per optimize iteration). Archiving blocks writes
  but never reads. The single-writer JSONL layout keeps the M4 SQLite swap cheap.

## 9. Risks

| # | Risk | Mitigation |
|---|------|------------|
| R1 | Small n + 10 responses → per-response overfitting | Independent GPs with sensible priors, CV score reporting, exploratory candidates that target model uncertainty |
| R2 | qNEHVI reference-point sensitivity on tiny data | Normalized objectives; weighted scalarization as v1 default, qNEHVI optional |
| R3 | Lab rounding moves a candidate off the predicted optimum | Post-rounding re-evaluation; report raw and rounded predictions side by side |
