# FormuLab

Bayesian optimization platform for lab formulation experiments.

Learn from small datasets (~25–30 runs, ~15 predictors, ~10 responses) and generate the
next batch of candidate formulas — **optimal** (exploitation) and **exploratory**
(uncertainty-driven) — until you converge on a final formulation around 45–50 total runs.

FormuLab is built for the regime where a lab bench, not a compute cluster, is the
expensive resource: every round must earn its runs. The search is deterministic under
a seed (NFR-1), every candidate respects the study's hard constraints (bounds,
categorical levels, sum-group caps), and the persisted study loop keeps an immutable
audit trail of every iteration.

## Status

Phases 1–5 are complete: the optimization engine (GP surrogates, multi-objective
acquisition, opt-in ensembles), the persisted study store (`FORMULAB_HOME`, default
`~/.formulab`), the benchmark harness (24 studies: 23 public + 1 synthetic stress),
the Phase 4.5 search-strategy grid (288 runs across 24 datasets × 4 configs × 3
seeds) that settled the default flags, and the M5 polish layer (2026-12-10): the
Streamlit web app, full CSV/JSON study export (NFR-3), and the analysis
views (correlation matrix, response profiles, Pareto front, sensitivity,
iteration history). The UI/UX overhaul (2026-12-17, branch `uiux/overhaul`):
dense-dashboard theme, grouped edgeless nav (STUDY / LOOP / ANALYSIS), four
analysis pages consolidated into one tabbed Analyze page, app-wide loop
progress strip, Overview rebuild (setup + hero insight cards), and a
persistent constraint-profile upload on Request:
[docs/plans/2026-12-17-uiux-overhaul.md](docs/plans/2026-12-17-uiux-overhaul.md).
Milestone history and acceptance verdicts:
[docs/plans/2026-12-05-next-phases.md](docs/plans/2026-12-05-next-phases.md) and
[docs/plans/2026-12-08-mo-suite-expansion.md](docs/plans/2026-12-08-mo-suite-expansion.md).
Requirements live in [PRD.md](PRD.md).

## How it works

One optimization call moves a study forward one round: validate → encode → fit
surrogates → sample a feasible pool → score it → emit candidates. The full
algorithm reference, with every diagram and the exact math per stage, is
[docs/algorithm.md](docs/algorithm.md). The short version:

```mermaid
flowchart TD
    SPEC["study spec (predictors, responses, sum groups)"] --> VALID["validate runs: bounds, levels"]
    DATA["runs CSV"] --> VALID
    VALID --> ENC["encode: continuous | one-hot | ordinal"]
    ENC --> FIT["GP surrogate per response (ARD Matern-5/2)"]
    FIT --> POOL["feasible pool, n=4000 (uniform or Sobol)"]
    POOL --> SCORE["acquisition score"]
    SCORE --> PATH{"which acquisition path?"}
    PATH -->|"single maximize objective"| EI["greedy expected improvement"]
    PATH -->|"multi-objective / target / minimize"| DES["weighted composite desirability"]
    EI --> OUT["candidates CSV: n optimal + n exploratory"]
    DES --> OUT
    OUT --> LAB["lab runs the batch"] --> INGEST["results ingest (run_id)"] --> VALID
```

Stage by stage (module links point at the implementation):

| Stage | What happens | Where |
|-------|--------------|-------|
| 1. Spec | Study definition: continuous/categorical predictors, responses (maximize/minimize/target, optimize vs monitor roles, weights, optional computed `formula`), sum-group caps | [`spec.py`](src/formulab/spec.py) |
| 2. Encode | Deterministic numeric layout: continuous passthrough, one-hot for unordered categoricals, ordinal column for ordered ones | [`encoding.py`](src/formulab/encoding.py) |
| 3. Surrogates | One GP per response (Matérn-5/2, ARD length scales, standardized inputs/targets); opt-in kernel ensemble and RF second opinion; formula responses bypass fitting entirely (exact, std ≡ 0) | [`model.py`](src/formulab/model.py), [`formula.py`](src/formulab/formula.py) |
| 4. Candidates | Feasible pool (uniform or Sobol) → optional lab-increment rounding + sum-group repair → hard constraint filter → distance filter → acquisition picks → optional L-BFGS-B polish | [`candidates.py`](src/formulab/candidates.py), [`acquisition.py`](src/formulab/acquisition.py), [`refine.py`](src/formulab/refine.py), [`constraints.py`](src/formulab/constraints.py) |
| 5. Persistence | Append-only run log (last-wins effective view), immutable iteration audit, warm-start GP thetas across rounds | [`store.py`](src/formulab/store.py), [`cli.py`](src/formulab/cli.py) |
| 6. Convergence | Stability flag: best-observed vector unchanged for 3 consecutive transitions | [`convergence.py`](src/formulab/convergence.py) |

Two design decisions worth knowing up front:

- **Multi-objective studies use composite desirability, not EI.** EI only answers
  "chance to beat the current best" and collapses once data is dense; a weighted
  Derringer–Suich desirability over predicted means ranks regions by trade-off
  quality. Single-maximize-objective studies keep the classic greedy-EI path.
- **Exploratory candidates chase uncertainty *and* emptiness.** The exploration
  score combines normalized predictive std (max across ensemble members) with a
  capped distance-to-nearest-observation term, so far-from-data regions are always
  exploration-worthy even when the GP is overconfident.

The Phase 4.5 grid settled the search-strategy defaults: **uniform pool, no
refinement, no warm-start** ship as defaults; Sobol pools, L-BFGS-B refinement, and
GP warm-start are opt-in (they help some problem shapes and hurt others — no problem
*shape* statistic predicts the winner). Full evidence:
[docs/plans/2026-12-08-mo-suite-expansion.md](docs/plans/2026-12-08-mo-suite-expansion.md).

## Quick start

Install (Python ≥ 3.11):

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"           # core (incl. Streamlit) + pytest/ruff
pip install -e ".[engine]"        # optional: BoTorch/GPyTorch (heavy: pulls torch)
```

Or with Poetry (pinned + hashed `poetry.lock` — reproducible on any machine):

```bash
poetry install --extras dev
poetry run streamlit run src/formulab/webapp.py   # launch the web app
poetry run pytest                                   # full test suite
```

Stateless one-shot (spec + existing data in, candidates out):

```bash
python -m formulab optimize \
  --spec study.json --data runs.csv \
  --n 3 --seed 0 --out candidates.csv
```

Persisted study loop (the intended workflow):

```bash
python -m formulab study create mystudy --spec study.json
python -m formulab results ingest mystudy --file runs.csv   # match by run_id
python -m formulab optimize --study mystudy --n 3 --out candidates.csv
python -m formulab results ingest mystudy --file results.csv # lab outcomes
python -m formulab study show mystudy                        # convergence signals
python -m formulab study list
```

Input formats:

- `study.json`: `{"name": ..., "predictors": [{"name", "min", "max", "off_value"?, "units"?} | {"name", "levels", "ordered"?, "off_value"?}],
  "responses": [{"name", "direction"?, "role"?, "weight"?, "target"?, "band"?, "formula"?}],
  "sum_groups": [{"name", "members", "cap"}]?,
  "cardinality_groups": [{"name", "members", "min_active"?, "max_active"?}]?,
  "sparsity_budget"?: int, "sparsity_explore"?: bool}`
- **Formula responses:** a response with a `"formula"` key (e.g. `"2*x1 + 3*x2"`) is computed
  exactly from continuous predictor values at ingest and at candidate evaluation — no GP, no
  uncertainty (std ≡ 0), and it enters acquisition as an exact direction. Whitelisted syntax:
  arithmetic operators, `sin/cos/tan/exp/log/sqrt/abs/min/max/pow`, constants `pi`/`e`, inline
  numeric literals, predictor names as variables. Continuous predictors only in v1; categorical
  references are rejected at spec validation.
- **Sparsity / cardinality constraints** (`cardinality_groups`, `sparsity_budget`): a predictor
  is *active* when its value differs from its off-value (default: min for continuous, first level
  for categorical; override per-predictor with `off_value`). `sparsity_budget=k` is sugar for a
  single max-active-k group over all predictors. These are **input constraints on the optimization
  and exploration** — they shape *proposed* points (pool sampling, refinement freeze, exploratory
  picks via `sparsity_explore`, default on). Observed runs that violate them are recorded silently:
  the surrogate trains on whatever the lab actually produced, and only proposals are constrained.
- `runs.csv`: columns `run_id,<predictors...>,<responses...>` — missing response cells
  are allowed (failed runs); every run is validated against the spec at ingest.

## Web app

A 9-page Streamlit app (`src/formulab/webapp.py`) over the same study store as
the CLI — the two stay interchangeable. Sidebar nav is grouped into **STUDY /
LOOP / ANALYSIS** sections (edgeless buttons; the active page is outlined):

```bash
pip install -e ".[web]" && streamlit run src/formulab/webapp.py
```

| Page (group) | What it does |
|------|--------------|
| Workflow (STUDY) | Splash landing page — the study loop at a glance |
| New study (STUDY) | Spec builder: predictors, responses, sum groups, cardinality groups, formula responses |
| Seed data (STUDY) | Upload initial runs CSV (validated, audited) |
| Overview (STUDY) | Study health at a glance: setup summary cards + hero insight cards (top correlations, top interactions, data insights) + saved constraint profile + convergence signals |
| Data (LOOP) | Browse/inspect the effective run table |
| Request candidates (LOOP) | Generate the next batch: optimal + exploratory, with predictions ± interval; persistent constraint-profile JSON upload (sticks until changed or cleared); grouped-card layout (Option B): Batch shape · Model & target · Constraints · Advanced cards + full-width Generate button |
| Iterations (LOOP) | Per-iteration records table + CV R² trajectory (M5) |
| Ingest results (LOOP) | Append lab outcomes by run_id |
| Analyze (ANALYSIS) | Tabs: Correlations (Pearson matrix, hierarchical-clustering toggle, M5) · Response profiles (M5) · Pareto front (M5) · Sensitivity (M5) · Model performance (latest CV R² bands + ARD length-scale relevance) |

## CLI reference

All commands run as `python -m formulab <command>` (no console-script entry point).

| Command | Purpose | Key flags |
|---------|---------|-----------|
| `optimize` | Generate the next candidate batch | `--spec`+`--data` (stateless) or `--study NAME`; `--n` (default 3), `--seed` (default 0), `--target`, `--n-explore`, `--weights name=value,...`, `--constraints profile.json`, `--rounding increments.json`, `--model gp\|ensemble\|ensemble+rf`, `--no-warm-start`, `--out` (required) |
| `study create` | Create a study from a spec file | `NAME --spec FILE` |
| `study list` | List studies with run counts | |
| `study show` | Show study status + convergence signals | `NAME` |
| `study archive` / `study rename` | Lifecycle management (archive blocks writes, never reads) | |
| `study delete` | Permanently remove a study (irreversible; works on archived studies too) | `NAME` |
| `study export` | Full study export (NFR-3, no lock-in) | `NAME --format json\|csv --out FILE` — json = lossless bundle (spec + effective runs + iterations + archived flag); csv = flat runs table (run_id, status, predictors, responses) that round-trips through `results ingest` |
| `results ingest` | Append lab outcomes, last-wins per run_id | `NAME --file FILE` |

Errors exit 1 with `error: <message>` on stderr. Note that the Phase 4.5 search
knobs (`--pool-method`, `--refine-top-k`, `--warm-start`) are flags on the
**benchmark harness** ([`benchmarks/run_benchmarks.py`](benchmarks/run_benchmarks.py))
and Python API — not on the user-facing `optimize` command; warm-start for persisted
studies is on by default and disabled with `--no-warm-start`.

## Repository layout

```
formulab/
├── src/formulab/              # the package
│   ├── spec.py                # study spec: predictors, responses, sum groups + validation
│   ├── encoding.py            # mixed-type predictor encoding (continuous / one-hot / ordinal)
│   ├── model.py               # surrogate models: GP (ARD Matern), kernel ensemble, RF
│   ├── acquisition.py         # multi-response acquisition: desirability + exploration score
│   ├── candidates.py          # candidate generation: pool sampling, selection, rounding, refinement
│   ├── refine.py              # L-BFGS-B acquisition refinement (opt-in, polish-only)
│   ├── constraints.py         # per-request hard constraint profiles
│   ├── dataset.py             # Run / Dataset + spec validation at ingest
│   ├── io.py                  # CSV import/export
│   ├── store.py               # persisted study store (~/.formulab, JSONL append-only) + export
│   ├── convergence.py         # convergence signals over iteration history
│   ├── viz.py                 # M5 analysis math: correlation matrix, input dependence, Pareto front, figures
│   ├── webapp.py              # 9-page Streamlit app over the study store (grouped nav)
│   ├── benchmarks.py          # benchmark harness: k-NN oracle, simulated lab loop, MO metrics
│   ├── cli.py                 # command-line interface
│   └── __main__.py            # `python -m formulab` entry
├── benchmarks/
│   ├── fetch.py               # reproducible public-data acquisition (UCI + OpenML/MTR)
│   ├── run_benchmarks.py      # benchmark runner: --seeds, --datasets, --models, --loop,
│   │                          #   --pool-method, --refine-top-k, --warm-start, --phase45
│   ├── specs/                 # 23 study-spec JSONs (one per public benchmark dataset)
│   ├── data/normalized/       # 23 normalized benchmark CSVs (committed for reproducibility)
│   └── results/               # committed result CSVs + run logs (grid verdicts)
├── tests/                     # pytest suite — 577 tests, TDD (tests first, always)
├── docs/
│   ├── algorithm.md            # full algorithm reference: pipeline, diagrams, math
│   ├── mockups/               # approved visualization mockups (M5 + UI/UX overhaul, PNG)
│   └── plans/                 # milestone records and acceptance verdicts
├── PRD.md                     # product requirements (goals, FRs, NFRs, risks)
└── README.md                  # you are here
```

## Benchmarks

The harness answers "does the optimizer actually find better points than random?" on
public data, with a k-NN oracle (k=5, standardized encoded space) standing in for the
lab. Protocol: 28 initial real rows, 5 rounds, 3 optimal + 1 exploratory candidate per
round; gap % measured against the dataset optimum.

```bash
python benchmarks/fetch.py                      # reproducible dataset acquisition
python benchmarks/run_benchmarks.py --seeds 3   # full grid (writes benchmarks/results/)
```

Committed results and the acceptance verdicts for every phase live in
[`benchmarks/results/`](benchmarks/results/) and the two plan documents linked above.
Known metric caveats (k-NN oracle saturation on dense datasets, `|gbest|` denominator
degeneracy near zero optima) are documented in
[docs/algorithm.md](docs/algorithm.md) and the MO-grid plan doc.

## Documentation map

| Document | What it covers |
|----------|----------------|
| [docs/algorithm.md](docs/algorithm.md) | **The algorithm, end to end**: pipeline flow charts, acquisition decision trees, per-stage math, invariants, known limitations |
| [PRD.md](PRD.md) | Product requirements: problem statement, goals G1–G8, functional requirements FR-1…FR-12, non-goals, risks |
| [docs/plans/2026-12-05-next-phases.md](docs/plans/2026-12-05-next-phases.md) | Milestone history (M0–M4.5), phase plans, known issues / tech debt |
| [docs/plans/2026-12-08-mo-suite-expansion.md](docs/plans/2026-12-08-mo-suite-expansion.md) | The 288-run multi-objective grid: protocol, verdict, shape-trend addendum |
| [docs/plans/2026-12-17-uiux-overhaul.md](docs/plans/2026-12-17-uiux-overhaul.md) | UI/UX overhaul: phases P0–P5, approved mockups, scope decisions |

## Development

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
pytest                    # 577 tests
ruff check src tests benchmarks
```

Convention: **TDD, always** — no production code without a failing test first
(RED → GREEN → refactor, atomic commits). The full suite must be green before any
commit lands.

## Roadmap

- **Phase 5 (M4/M5): web UI + polish — complete.** The Streamlit app over the study
  store (`src/formulab/webapp.py`) shipped in iterations on 2026-12-08 (study setup,
  data table, candidate request, results ingest, convergence dashboard, Workflow
  splash, seed-data upload, help tooltips) and M5 on 2026-12-10 (Iterations page,
  Correlations matrix, Response profiles, Pareto front, Sensitivity views, CSV/JSON
  export). Launch: `pip install -e ".[web]" && streamlit run src/formulab/webapp.py`.
- **UI/UX overhaul (branch `uiux/overhaul`, 2026-12-17):** dense-dashboard
  theme, grouped edgeless sidebar nav (STUDY / LOOP / ANALYSIS), analysis pages
  consolidated into a tabbed Analyze page, app-wide loop progress strip,
  Overview rebuilt as setup summary + hero insight cards, and a persistent
  constraint-profile upload on Request. 565 tests green. See
  [docs/plans/2026-12-17-uiux-overhaul.md](docs/plans/2026-12-17-uiux-overhaul.md).
- **Model performance panel (2026-12-17):** fifth Analyze tab — latest CV R²
  per response with green/yellow/red threshold bands (the correlation-table
  convention) and an ARD length-scale relevance view turning fitted GP thetas
  (and their ConvergenceWarnings) into a legible table. 577 tests green.
- **Per-study landscape probe (proposed, 2026-12-08):** the MO grid showed no
  problem-*shape* statistic predicts which search strategy wins — the deciding factor
  is internal landscape structure (correlation, ruggedness, GP fit quality). The probe
  measures the user's actual study and recommends pool/acquisition settings per study,
  instead of shipping one static default. See
  [docs/plans/2026-12-05-next-phases.md](docs/plans/2026-12-05-next-phases.md).
- **Backlog (proposed):** multi-budget/sweep view (empirical sparsity-budget
  exploration across the loop), packaging, docs site, performance hardening.
