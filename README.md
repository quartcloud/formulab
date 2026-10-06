# FormuLab

Bayesian optimization platform for lab formulation experiments.

Learn from small datasets (~25–30 runs, ~15 predictors, ~10 responses) and generate the
next batch of candidate formulas — **optimal** (exploitation) and **exploratory**
(uncertainty-driven) — until you converge on a final formulation around 45–50 total runs.

## Status

M0 — scaffolded. See [PRD.md](PRD.md) for the full product requirements document,
milestones, and open questions.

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
