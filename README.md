# FormuLab

Bayesian optimization platform for lab formulation experiments.

Learn from small datasets (~25–30 runs, ~15 predictors, ~10 responses) and generate the
next batch of candidate formulas — **optimal** (exploitation) and **exploratory**
(uncertainty-driven) — until you converge on a final formulation around 45–50 total runs.

## Status

M3 (model ensembles, opt-in `--model gp|ensemble|ensemble+rf`) and the study-persistence
phase (M3.5) are complete: studies persist under `FORMULAB_HOME` (default `~/.formulab`)
with an append-only runs log, results ingestion by run id, convergence signals, and an
immutable iteration audit log. The benchmark harness can drive the full persisted loop
(`run_benchmarks.py --loop`). See
[docs/plans/2026-12-05-next-phases.md](docs/plans/2026-12-05-next-phases.md) and
[PRD.md](PRD.md) for milestones and open questions.

## Quick start

Stateless one-shot:

```bash
python -m formulab optimize \
  --spec study.json --data runs.csv \
  --n 3 --seed 0 --out candidates.csv
```

Persisted study loop (Phase 4):

```bash
python -m formulab study create mystudy --spec study.json
python -m formulab results ingest mystudy --file runs.csv   # match by run_id
python -m formulab optimize --study mystudy --n 3 --out candidates.csv
python -m formulab results ingest mystudy --file results.csv # lab outcomes
python -m formulab study show mystudy                        # convergence signals
python -m formulab study list
```

`study.json`: `{"name": ..., "predictors": [{"name", "min", "max"}], "responses": [{"name", "direction"?}], "sum_groups": [{"name", "members", "cap"}]?}`
`runs.csv`: columns `run_id,<predictors...>,<responses...>` — missing response cells are allowed.

## Development

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"          # core + test tooling
pip install -e ".[engine]"       # BoTorch/GPyTorch (heavy: pulls torch)
pytest
```

## Layout

```
src/formulab/   package code
tests/          pytest suite (TDD — tests first, always)
PRD.md          product requirements document
```
