# FormuLab

Bayesian optimization platform for lab formulation experiments.

Learn from small datasets (~25–30 runs, ~15 predictors, ~10 responses) and generate the
next batch of candidate formulas — **optimal** (exploitation) and **exploratory**
(uncertainty-driven) — until you converge on a final formulation around 45–50 total runs.

## Status

M1 complete: study specs (predictors + bounded-sum groups), CSV import with validation,
per-response GP surrogates with CV reporting, and EI-based optimal candidate batches via CLI.
See [PRD.md](PRD.md) for the full product requirements document, milestones, and open questions.

## Quick start

```bash
python -m formulab optimize \
  --spec study.json --data runs.csv \
  --n 3 --seed 0 --out candidates.csv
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
