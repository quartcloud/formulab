"""Tests: multi-response optimal batches and exploratory (UCB) candidates."""

import numpy as np

from formulab.candidates import generate_candidates
from formulab.dataset import Dataset, Run
from formulab.encoding import Encoding
from formulab.model import fit_response_models
from formulab.spec import PredictorSpec, ResponseSpec, StudySpec


def _two_response_study(n=30, seed=5):
    """y1 peaks at x=0.2, y2 peaks at x=0.8 (both maximize)."""
    spec = StudySpec(
        name="two",
        predictors=(PredictorSpec(name="x", min=0.0, max=1.0),),
        responses=(
            ResponseSpec(name="y1", direction="maximize", weight=1.0),
            ResponseSpec(name="y2", direction="maximize", weight=1.0),
        ),
    )
    rng = np.random.default_rng(seed)
    x = np.sort(rng.uniform(0.0, 1.0, n))
    y1 = -(x - 0.2) ** 2 + rng.normal(0.0, 0.005, n)
    y2 = -(x - 0.8) ** 2 + rng.normal(0.0, 0.005, n)
    ds = Dataset(spec)
    for i in range(n):
        ds.add_run(Run(f"r{i}", {"x": float(x[i])}, {"y1": float(y1[i]), "y2": float(y2[i])}))
    enc = Encoding(spec)
    X = enc.encode_batch([{"x": float(v)} for v in x])
    models = fit_response_models({"y1": (X, y1), "y2": (X, y2)})
    return spec, ds, enc, models


def test_multi_objective_optimal_candidates_seek_compromise():
    spec, ds, enc, models = _two_response_study()
    cands = generate_candidates(spec, ds, models, encoding=enc, n=3, seed=7)
    assert len(cands) == 3
    xs = [c.values["x"] for c in cands]
    # equal weights: the compromise region (0.4-0.6) should dominate picks;
    # at least one candidate must sit between the two single-response optima
    assert any(0.35 <= x <= 0.65 for x in xs), f"no compromise-region pick among {xs}"


def test_exploratory_candidates_tagged_and_distinct():
    spec, ds, enc, models = _two_response_study()
    cands = generate_candidates(spec, ds, models, encoding=enc, n=2, n_explore=2, seed=3)
    assert len(cands) == 4
    kinds = [c.kind for c in cands]
    assert kinds[:2] == ["optimal", "optimal"]
    assert kinds[2:] == ["explore", "explore"]
    # no duplicate formulas across the whole batch
    seen = set()
    for c in cands:
        key = tuple(round(v, 6) if isinstance(v, float) else v for v in c.values.values())
        assert key not in seen
        seen.add(key)


def test_exploratory_candidates_carry_predictions():
    spec, ds, enc, models = _two_response_study()
    cands = generate_candidates(spec, ds, models, encoding=enc, n=1, n_explore=1, seed=11)
    for c in cands:
        assert set(c.predicted) == {"y1", "y2"}
        for mean, std in c.predicted.values():
            assert np.isfinite(mean) and std >= 0


def test_no_exploratory_by_default():
    spec, ds, enc, models = _two_response_study()
    cands = generate_candidates(spec, ds, models, encoding=enc, n=3, seed=1)
    assert all(c.kind == "optimal" for c in cands)
