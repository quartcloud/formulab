# FormuLab Algorithm Guide

How FormuLab turns a study spec plus observed runs into the next batch of
candidate formulations. This document is the algorithm's source of truth: every
stage links to the module that implements it. If the code and this document
ever disagree, the code wins — fix the document.

Product requirements live in [PRD.md](../PRD.md); milestone history and
acceptance verdicts live in [docs/plans/](plans/).

## Pipeline at a glance

```mermaid
flowchart TD
    SPEC["study spec JSON (predictors, responses, sum groups)"] --> VALID
    DATA["runs CSV (run_id + predictors + responses)"] --> VALID
    VALID["validate every run: bounds, levels"] --> DS["Dataset of validated runs"]
    DS --> ENC["Encoding: continuous | one-hot | ordinal"]
    ENC --> FIT["one surrogate per response: GP / kernel ensemble / +RF"]
    FIT --> POOL["feasible candidate pool, n=4000: uniform or Sobol"]
    POOL --> RND{"rounding increments set?"}
    RND -->|yes| SNAP["snap to lab grid + sum-group repair + dedupe"]
    RND -->|no| DIST
    SNAP --> DIST["distance filter vs observed runs (standardized encoded space)"]
    DIST --> ACQ{"acquisition path"}
    ACQ -->|"single maximize objective"| EI["greedy expected improvement"]
    ACQ -->|"multi-objective / minimize / target"| DES["weighted composite desirability"]
    EI --> REF{"refine_top_k > 0?"}
    DES --> REF
    REF -->|yes| LB["L-BFGS-B polish of top-k (polish-only guarantee)"]
    REF -->|no| EXP
    LB --> EXP["exploratory picks: UCB + sparsity distance"]
    EXP --> OUT["candidates CSV: values + predicted mean/std + score"]
    OUT --> LOOP["persisted study loop (store.py + cli.py)"]
    LOOP --> CONV["convergence signals (convergence.py)"]
    LOOP -.-> VIZ["M5 analysis (viz.py): correlation matrix, response profiles, Pareto front, sensitivity"]
    VIZ -.-> UI["Streamlit web app (webapp.py) + study export"]
```

The loop is closed by the study store: every `optimize --study` iteration
appends an immutable audit record, and every lab result is ingested by run id.
The full persisted-loop sequence diagram is in
[Stage 5](#stage-5--study-loop--persistence).

---

## Stage 1 — Study spec (`src/formulab/spec.py`)

The spec is the single source of truth for what a study is:

- **Predictors** — continuous (`PredictorSpec`: `min`, `max`, `units`) or
  categorical (`CategoricalSpec`: explicit `levels`, optional `ordered` flag).
- **Responses** (`ResponseSpec`) — `direction` ∈ {maximize, minimize, target},
  `role` ∈ {optimize, monitor}, importance `weight`, optional `target`/`band`
  for target-direction responses, optional **`formula`** for computed
  (deterministic) responses. Monitor responses are fit and reported
  (interaction tracking) but **excluded from acquisition**.
- **Sum groups** (`SumGroup`) — named groups of *continuous* predictors whose
  values must sum to at most `cap` (e.g., formula components capped at
  100% − fixed unmodeled portion).
- **Cardinality groups** (`CardinalityGroup`) — named subsets of predictors
  with `min_active`/`max_active` bounds on how many members may be *active*
  (value ≠ off-value; off-value = min for continuous, first level for
  categorical, or an explicit `off_value` override). `sparsity_budget=k` is
  sugar: a single max-active-k group over all predictors (`effective_
  cardinality_groups`). `sparsity_explore` (default on) controls whether
  exploratory picks honor the same constraint.

**Proposal-only semantics (Chris, 2026-12-09):** sum-group caps and cardinality
groups are input constraints on the optimization and exploration — they shape
*proposed* points (pool sampling, refinement freeze, exploratory picks), while
observed runs that violate them are recorded silently. The surrogate trains on
whatever the lab actually produced; only proposals are constrained.

All structural validation happens in `__post_init__` (min < max, duplicate
names, sum-group membership, categorical members rejected) and again **per run
at ingest** via `dataset.validate_run` (bounds, categorical levels,
completed-runs-must-have-response-data). Specs round-trip through JSON with
`spec_from_dict` / `spec_to_dict`.

## Stage 2 — Encoding (`src/formulab/encoding.py`)

Predictors are mapped to one deterministic numeric layout (`Encoding`):

- Continuous predictors pass through as-is (spec order).
- Unordered categorical predictors become **one-hot blocks** (one column per
  level); `ordered` categoricals become a single ordinal column (0..k−1).
- `encode` / `encode_batch` are the rowwise paths; `encode_frame` is the
  vectorized whole-frame path with an identical layout contract (added for
  benchmark scale — the rowwise path boxes every cell into a Python object,
  ~300 MB of churn per call at rf2 scale).
- Unknown categorical levels are rejected at encode time, never silently
  extrapolated.

Distance computations downstream (filters, exploration) operate in **encoded
space standardized by observed ranges**, so a categorical level change counts
as real movement.

## Stage 3 — Surrogate models (`src/formulab/model.py`)

One surrogate per response, fitted on standardized inputs/targets:

```mermaid
flowchart TD
    QRY{"response has a formula?"} -->|yes, any --model| FM["FormulaModel: exact evaluation, std ≡ 0 (no fitting)"]
    QRY -->|no| Q{"--model flag"}
    Q -->|gp, default| GP["ResponseModel: GP per response"]
    Q -->|ensemble| ENS["EnsembleModel: 3 kernel families"]
    Q -->|ensemble+rf| ENSRF["EnsembleModel + RF second opinion"]
    GP --> K["kernel: ConstantKernel * Matern(nu=2.5) + WhiteKernel, ARD length scales"]
    ENS --> MF["members: Matern-5/2, Matern-3/2, RBF (all fitted on the same data)"]
    ENSRF --> MF
    ENSRF --> RF["RFModel: per-tree variance as uncertainty proxy"]
```

- **`ResponseModel` (default).** scikit-learn `GaussianProcessRegressor`,
  Matérn-5/2 kernel with **ARD per-predictor length scales** + white noise
  term; inputs standardized with a `StandardScaler`, targets standardized by
  mean/std; hyperparameters optimized by L-BFGS-B on the marginal likelihood
  with `n_restarts_optimizer=3` by default. Predictions return mean and std in
  the original target scale. `isotropic=True` (single shared length scale) is
  the opt-in fast mode.
- **`EnsembleModel` (opt-in `--model ensemble|ensemble+rf`).** One GP per
  kernel family (Matérn-5/2, Matérn-3/2, RBF), combined as
  `mean = Σ wᵢμᵢ`, `var = Σ wᵢσᵢ² + λ·Σ wᵢ(μᵢ − mean)²`. The λ term inflates
  uncertainty where members disagree — kernel misspecification shows up exactly
  where the true surface is hard.
- **`RFModel` (opt-in `ensemble+rf`).** Random forest; uncertainty is the
  per-tree prediction variance — a *proxy*, not a calibrated posterior.
- **`FormulaModel` (computed/formula responses).** A response carrying a
  `formula` never goes through GP/ensemble fitting, whatever `--model` says:
  the expression is compiled once by the AST-whitelist evaluator
  ([`formula.py`](../src/formulab/formula.py) — arithmetic operators,
  sin/cos/tan/exp/log/sqrt/abs/min/max/pow, constants pi/e, inline numeric
  literals, predictor names as variables; anything else is rejected at compile
  time) and evaluated **exactly** on every query. Predictive std is identically
  zero; the acquisition layers already guard degenerate ranges (std clamps,
  flat-range desirability fallback), so formula responses enter acquisition as
  an exact direction without destabilizing the other responses. Formula values
  are also computed at **ingest** on every write path (`dataset.enrich_run`:
  supplied formula cells are overwritten with the exact computed value; pending
  proposal runs pass through untouched so they never leak into training data).
  Continuous predictors only in v1 — categorical references are rejected at spec
  validation.
- **Warm-start.** `ResponseModel(theta0=)` seeds the kernel's initial theta
  from a previous iteration's fitted hyperparameters (length-guarded; wrong
  length or non-finite falls back silently to cold fit). `.theta` exposes the
  fitted vector for persistence.
- **`cv_report()`** gives K-fold CV R² per fit; fold models reuse the main
  fit's optimized kernel instead of re-running the marginal-likelihood search
  (this was the dominant hidden cost before Phase 2).
- The duck-typed `SurrogateModel` contract (`.y`, `.predict`,
  `.member_stds`, `.cv_report`, `.family`) is what the acquisition and
  candidate layers depend on.

**Verdict history:** ensembles never won the gap-to-optimum benchmark metric,
so `gp` stays the default; ensemble modes ship opt-in (see
[Phase 3 verdict](plans/2026-12-05-next-phases.md)).

## Stage 4 — Candidate generation (`src/formulab/candidates.py`)

`generate_candidates(spec, dataset, models, ...)` produces the batch:
`n` optimal + `n_explore` exploratory candidates. This is where the
algorithm's two decision trees live.

### 4.1 Feasible pool sampling

`sample_feasible_points(spec, n, seed, method)` draws `n` feasible rows
(default `n_samples=4000`):

| Path | Free continuous dims | Sum-group members | Categoricals |
|------|--------------------|--------------------|--------------|
| `uniform` (default) | uniform on bounds | split random total S ~ U(0, cap) with Dirichlet(1) proportions; rejection on per-predictor bounds | uniform draw from levels |
| `sobol` (opt-in) | scrambled Sobol sequence (`random_base2(k)`, prefix-sliced to n) | same Dirichlet rejection path | round-robin over levels (exactly balanced) |

Both are deterministic per seed. The Sobol pool is the Phase 4.5 low-
discrepancy option; it measurably helps continuous-box problems (auto_mpg,
wine_white) but **aliases with categorical predictors** on energy_efficiency,
which is why uniform stays the default everywhere.

### 4.2 Rounding to lab increments (optional)

`round_to_increments` snaps continuous predictors to the configured grid,
clamps to bounds, and repairs sum groups by stepping down the member with the
most headroom one increment at a time until the cap holds. Exact grid
collisions collapse (dedupe); if the rounded grid leaves fewer distinct
feasible points than requested, generation **fails loudly**. All scoring and
prediction then happens at the bench-realizable point — never on a value the
lab cannot mix.

### 4.3 Hard constraint profiles (optional)

`constraints.ConstraintProfile` filters the pool per request: predictor
min/max, group caps, and *predicted* response floors/ceilings (which require
the caller to pass predictions). An infeasible profile raises rather than
silently returning nothing.

### 4.4 Acquisition path decision tree

```mermaid
flowchart TD
    START["generate_candidates"] --> Q1{"--target given?"}
    Q1 -->|yes| DES["composite desirability path"]
    Q1 -->|no| Q2{"exactly one optimize response AND direction = maximize?"}
    Q2 -->|yes| EI["greedy expected improvement path"]
    Q2 -->|no| DES
    EI --> EID["EI = mean - f_best + std * (phi(z) + z * Phi(z)), z = (mean - f_best)/std"]
    EID --> UPD["f_best updated after each pick (greedy Kriging-believer)"]
    DES --> DSC["score = weighted mean of per-response desirabilities at predicted means"]
    DSC --> DSC2["maximize/minimize: linear normalization vs observed range; target: band desirability (1 inside band, linear decay to 0 one band-width beyond each edge)"]
    UPD --> MASK["neighborhood mask: each pick excludes points within min_dist (standardized space)"]
    DSC2 --> MASK
```

- **EI path** (M1 behavior): greedy Kriging-believer expected improvement
  against the best of observed values, with `f_best` raised after every pick.
  Direction-aware: a minimize response is maximized as −y.
- **Composite desirability path** (multi-objective, and any single-objective
  study with an explicit `--target` or non-maximize direction): weighted
  arithmetic mean of per-response desirabilities (Derringer–Suich style) over
  *predicted means only*. EI only sees "chance to beat current best" and
  collapses once data is dense; desirability ranks regions by trade-off
  quality — the Pareto-compromise surface.
- Both paths then apply the **distance filter**: an adaptive minimum distance
  to observed runs (a fraction — tried at 1.0, 0.5, 0.25 of the median
  nearest-neighbor spacing — halving until eligible points remain) so picks
  never stack on known data; the filter relaxes entirely if the pool is
  exhausted near data. The neighborhood mask spreads *within-batch* picks.

### 4.5 Exploratory picks (`src/formulab/acquisition.py`)

`exploratory_score` maximizes a combination of two signals, per optimize-role
response with positive weight:

1. **Normalized predictive uncertainty** — for ensembles, the max across
   member stds (explore should chase regions where *any* member is unsure).
2. **Input-space sparsity** — distance to the nearest observation, in units of
   median NN spacing, **capped at 2.0**. Pure GP-UCB is unreliable at small n
   (a large learned length scale makes the kernel overconfident in data gaps);
   the distance term guarantees far-from-data regions are always
   exploration-worthy, and the cap keeps empty corners from always winning.

### 4.6 L-BFGS-B refinement (opt-in `refine_top_k`)

`src/formulab/refine.py` + `candidates._refine_optimal` polish the top-k
scoring optimal candidates in **unit-box coordinates** (`lo + u·(hi − lo)`,
`u ∈ [0,1]`):

- Sum-group caps enter as linear constraints `w·u ≤ cap − Σ lo`, enforced by
  a quadratic penalty (weight 1e6) inside the optimizer.
- Gradients are central-difference FD probes (the GP mean is smooth but not
  analytically traced through sklearn's optimizer).
- Categorical levels are held fixed — discrete, no gradient.
- **Polish-only guarantee:** a refined candidate replaces its start only when
  its recomputed acquisition score is no worse. Refinement can never lower the
  best score the selection step achieved; the sampling pool remains the global
  explorer.
- Decoded values are clipped to `[min, max]` — `lo + u·(hi − lo)` at u = 1
  does not reproduce `hi` exactly in float64, and the Dataset bounds contract
  must hold (regression-tested in `tests/test_refine_bounds.py`).

### 4.7 Phase 4.5 knobs: what ships where

| Knob | User CLI | Benchmark harness | Python API |
|------|----------|-------------------|------------|
| pool method | — | `run_benchmarks.py --pool-method uniform\|sobol` | `generate_candidates(pool_method=)`, `simulate(pool_method=)` |
| refinement | — | `--refine-top-k K` | `generate_candidates(refine_top_k=)`, `simulate(refine_top_k=)` |
| GP warm-start | `optimize --study` warm-starts **by default**; `--no-warm-start` disables | `--warm-start` | `ResponseModel(theta0=)`, `simulate(warm_start=)` |

The 288-run expanded grid verdict (2026-12-08): **uniform stays the default
everywhere**; sobol/refine/warm ship opt-in. No problem-*shape* statistic
predicts which strategy wins — the deciding factor is internal landscape
structure, which motivates the proposed per-study probe (roadmap).

## Stage 5 — Study loop & persistence (`src/formulab/store.py`, `src/formulab/cli.py`)

```mermaid
sequenceDiagram
    participant U as User CLI
    participant ST as Study store
    participant EN as Engine
    participant LB as Lab bench

    U->>ST: study create (spec.json)
    U->>ST: results ingest --file (runs.jsonl, last-wins)
    U->>EN: optimize --study NAME
    EN->>ST: load spec + effective runs
    EN->>EN: fit surrogates, sample pool, score, refine
    EN->>ST: append pending runs + iteration audit record
    EN-->>U: candidates CSV + convergence signals
    U->>LB: run the batch at the bench
    LB-->>U: measured responses
    U->>ST: results ingest (runs.jsonl)
    Note over EN,ST: repeat until the stability flag fires
```

- **Store layout** (root via `FORMULAB_HOME`, default `~/.formulab`):
  per study — `spec.json` (canonical spec), `status.json` (archived flag),
  `runs.jsonl` (**append-only** run log; effective view = last-wins per run_id
  in first-appearance order, full history kept for the NFR-4 audit trail),
  `iterations.jsonl` (immutable per-iteration record: version, config hash,
  seed, model, fitted theta, candidates with predicted mean/std, outcomes).
- **`optimize --study`** requires an active study with ≥1 completed run,
  numbers iterations (`it{N:03d}-` run-id prefix), warm-starts GP thetas from
  the store unless `--no-warm-start`, appends pending candidate runs + the
  iteration audit record, and prints convergence signals.
- **`results ingest`** matches by run id; failed runs are kept in history but
  excluded from training (`Dataset.training_frame` drops rows with no non-NaN
  response).
- **Archive** blocks writes but never reads; **rename** is a directory move
  with collision checks.
- The single-writer JSONL layout keeps the M4 SQLite swap cheap.

## Stage 6 — Convergence signals (`src/formulab/convergence.py`)

`convergence_report(records, patience=3)` aggregates the iteration history:

- **best observed** per response (direction-aware, computed by the CLI which
  knows the spec),
- **predicted improvement** (room left, positive = room left) and
  **interval width** at the current optimum,
- **stability flag**: the best-observed vector unchanged for `patience`
  consecutive transitions — the G8 "is ~45–50 runs enough?" signal.

The module only aggregates; direction handling lives in the CLI layer.

## Stage 7 — Benchmark harness (`src/formulab/benchmarks.py`)

The harness answers "does the optimizer actually find better points than
random?" on public data:

- **24 benchmark studies** (`BENCHMARK_NAMES`): 23 real public datasets
  (UCI + OpenML/MTR; specs in `benchmarks/specs/`, normalized CSVs in
  `benchmarks/data/normalized/`) plus one synthetic stress study (d=15,
  m=10) generated in code. Reproducible acquisition: `benchmarks/fetch.py`.
- **k-NN oracle** (k=5, standardized encoded space): stands in for the lab —
  the "true" value of a candidate is the mean of its 5 nearest real rows.
  Identical across all configs, so gap differences reflect search strategy
  only. **Caveat:** the oracle saturates on dense datasets (candidates
  collapse toward local data averages) — quote it wherever results are cited.
- **Protocol:** `n_init=28` real rows, 5 rounds, 3 optimal + 1 exploratory
  candidate per round; `simulate()` runs the whole loop in memory,
  `run_benchmarks.py --loop` drives the *persisted* study loop instead
  (Phase 4 acceptance showed the store is math-transparent: gap matches
  `simulate()` exactly on all 6 legacy datasets).
- **Metrics:** per-target gap % vs the dataset optimum, averaged
  (`mean_gap_pct_all` → `gap_all_pct` in summary CSVs). Known artifact: the
  `|gbest|` denominator degenerates when the true optimum is near zero
  (0.0% or >100% values); within-dataset config ordering stays valid,
  cross-dataset comparison of absolute gaps does not.

## Stage 8 — Analysis & visualization (M5, `src/formulab/viz.py`, `src/formulab/webapp.py`)

The M5 layer is a read-only analysis surface over the persisted store — all math
lives headless in `viz.py` (Agg-safe, unit-tested); the Streamlit layer in
`webapp.py` only lays out widgets and figures. Mockups approved by Chris live in
`docs/mockups/`.

- **Correlation matrix** (`correlation_matrix` → `correlation_figure`): pairwise-complete
  Pearson r over the encoded design matrix — predictors in spec order, then responses.
  Ordinal categoricals encode 0..k-1; unordered categoricals are excluded entirely
  (Chris, 2026-12-09). Failed-run NaN response cells drop out per-pair, not globally;
  pairs with < 2 complete observations or zero-variance columns score 0. Diagonal
  cells carry each variable's distribution; the color scale is flipped (blue = positive)
  per Chris's mockup-1 feedback.
- **Response profiles** (`candidate_profiles`, `training_by_response` →
  `profile_summary_frame`, `response_profile_chart`): candidates from the
  newest iteration record, rendered as native Streamlit components instead of
  a matplotlib image (Chris, 2026-12-10). The detail view is a faceted
  altair chart — one horizontal strip per response, each with its own x
  scale, so large cross-response magnitude differences stop squashing
  small-scale responses into a line (Chris, 2026-12-11): faint boxplot of
  observed training values, red point at the predicted mean (hover for
  mean/std/train-n), red 95% CI rule (skipped for exact formula responses),
  green target band + centre line for target-direction responses. Strips
  follow spec response order. Enabled for every response regardless of role
  (Chris, 2026-12-09).
- **Pareto front** (`pareto_front_indices` → `pareto_figure`): direction-aware dominance
  over the full candidate set — maximize (higher), minimize (lower), target (closer to
  target, via utility `−|value − target|`). Identical points never dominate each other.
  Rings only; a connecting line is drawn only when the dominance space is exactly 2-D
  and fully directional (`pareto_connects_front`).
- **Sensitivity / interaction** (`input_dependence` → `sensitivity_figure`,
  `interaction_figure`): per response, one signed dependence score per predictor —
  Spearman ρ for continuous/ordinal inputs, correlation ratio
  η = √(between-group SS / total SS) for unordered categorical ones; constant columns
  score 0.0. The interaction view fits a GP surrogate mean over two user-picked
  continuous axes (filled-contour surface).
- **Export** (`store.export_bundle`, `store.export_runs_frame`):
  `formulab study export NAME --format json|csv --out FILE` — JSON = lossless bundle
  (spec + effective last-wins runs + full iteration history + archived flag +
  version/exported_at provenance); CSV = flat runs table (run_id, status, predictors,
  responses in spec order) that round-trips through `results ingest`. Satisfies NFR-3.

## Invariants & guarantees

1. **Determinism (NFR-1):** same data + seed + config → identical candidates.
   Every random draw is seeded (`np.random.default_rng(seed)`); parallel
   per-response GP fits are numerically identical to serial with a pinned
   `random_state` (regression-tested).
2. **Bounds contract:** every run's bounds and categorical levels are validated
   at ingest (sum-group caps and cardinality groups are proposal-only and are
   never enforced against observed runs); refined candidates are clipped to
   `[min, max]`; encoding rejects unknown categorical levels.
3. **Polish-only refinement:** an L-BFGS-B refined candidate only replaces its
   start when its score is no worse.
4. **Failed runs:** excluded from training, retained in history.
5. **Fail loudly:** infeasible constraint profiles, exhausted rounding grids,
   and missing response data raise instead of degrading silently.
6. **Audit trail (NFR-4):** every optimize iteration is persisted with version
   + config hash + seed + fitted theta + candidates + outcomes.

## Known limitations

- **Sobol pool + categorical aliasing:** round-robin categorical assignment
  correlates with the Sobol row structure (energy_efficiency gap 15.7% →
  25.1%); uniform stays default. Fix candidates: stratified/shuffled
  categorical draws. Tracked as tech debt.
- **k-NN oracle saturation** on dense datasets compresses formulab-vs-random
  differences (concrete, stress).
- **GP cost is O(n³):** the engine targets n < ~10k (rf2 at 7,679 rows is the
  benchmark memory sink); the PRD non-goals cap the design regime at n < 200,
  d ≤ ~25 for the *product* target scale.
- **Gap-metric degeneracy** near zero optima (see Stage 7).
