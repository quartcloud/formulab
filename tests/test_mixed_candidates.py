"""Tests: candidate generation on studies mixing continuous + categorical predictors."""

import numpy as np

from formulab.candidates import generate_candidates, sample_feasible_points
from formulab.dataset import Dataset, Run
from formulab.encoding import Encoding
from formulab.model import fit_response_models
from formulab.spec import CategoricalSpec, PredictorSpec, ResponseSpec, StudySpec


def _mixed_study(n=24, seed=11):
    """y = -(x-0.3)^2 - 0.5*[supplier=B] + noise; optimum at x=0.3, supplier=A."""
    spec = StudySpec(
        name="mix",
        predictors=(
            PredictorSpec(name="x", min=0.0, max=1.0),
            CategoricalSpec(name="supplier", levels=("A", "B")),
        ),
        responses=(ResponseSpec(name="y"),),
    )
    rng = np.random.default_rng(seed)
    x = np.sort(rng.uniform(0.0, 1.0, n))
    sup = [rng.choice(["A", "B"]) for _ in range(n)]
    y = -(x - 0.3) ** 2 - 0.5 * (np.array(sup) == "B") + rng.normal(0.0, 0.01, n)

    ds = Dataset(spec)
    enc = Encoding(spec)
    X = np.vstack([enc.encode({"x": float(x[i]), "supplier": sup[i]}) for i in range(n)])
    for i in range(n):
        ds.add_run(Run(f"r{i}", {"x": float(x[i]), "supplier": sup[i]}, {"y": float(y[i])}))
    models = fit_response_models({"y": (X, y)})
    return spec, ds, enc, models


def test_sample_feasible_includes_categorical_levels():
    spec, _, _, _ = _mixed_study()
    rows = sample_feasible_points(spec, n=200, seed=3)
    assert len(rows) == 200
    for r in rows:
        assert set(r) == {"x", "supplier"}
        assert 0.0 <= r["x"] <= 1.0
        assert r["supplier"] in ("A", "B")


def test_sample_feasible_deterministic():
    spec, _, _, _ = _mixed_study()
    a = sample_feasible_points(spec, n=50, seed=9)
    b = sample_feasible_points(spec, n=50, seed=9)
    assert a == b


def test_mixed_candidates_valid_and_deterministic():
    spec, ds, enc, models = _mixed_study()
    c1 = generate_candidates(spec, ds, models, encoding=enc, n=3, seed=4)
    c2 = generate_candidates(spec, ds, models, encoding=enc, n=3, seed=4)
    assert [c.values for c in c1] == [c.values for c in c2]
    observed = [r.values for r in ds.runs]
    for c in c1:
        assert 0.0 <= c.values["x"] <= 1.0
        assert c.values["supplier"] in ("A", "B")
        # never an exact duplicate of an observed run
        assert all(c.values != o for o in observed)


def test_mixed_candidates_seek_optimum():
    spec, ds, enc, models = _mixed_study(n=30)
    cands = generate_candidates(spec, ds, models, encoding=enc, n=4, seed=0)
    best = min(cands, key=lambda c: abs(c.values["x"] - 0.3))
    assert abs(best.values["x"] - 0.3) < 0.15


def test_mixed_candidate_predictions_finite():
    spec, ds, enc, models = _mixed_study()
    for c in generate_candidates(spec, ds, models, encoding=enc, n=2, seed=0):
        mean, std = c.predicted["y"]
        assert np.isfinite(mean) and std >= 0
