"""RED: refined candidates must satisfy the study spec's predictor bounds.

The L-BFGS refinement decode ``lo + u * (hi - lo)`` does not reproduce ``hi``
exactly in float64 when u == 1.0 (e.g. lo=46.807, hi=234.821 decodes to
234.82100000000003), which violates the Dataset's bounds contract. Refined
candidate values must be clipped to [min, max] regardless of what the
optimizer returns.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

import formulab.refine as refine_mod
from formulab.benchmarks import Dataset, Encoding, rows_to_runs
from formulab.candidates import generate_candidates
from formulab.model import fit_response_models
from formulab.spec import PredictorSpec, ResponseSpec, StudySpec


def _nasty_bounds_study() -> tuple[StudySpec, pd.DataFrame]:
    """Study whose predictor bounds trigger the float decode overshoot."""
    rng = np.random.default_rng(0)
    n, d = 60, 3
    X = rng.uniform(0.0, 1.0, size=(n, d))
    # (46.807, 234.821): lo + (hi - lo) != hi in float64
    bounds = [(46.807, 234.821), (0.0, 1.0), (-13.5, 912.25)]
    predictors = tuple(
        PredictorSpec(name=f"x{i}", min=lo, max=hi) for i, (lo, hi) in enumerate(bounds)
    )
    responses = (ResponseSpec(name="y", direction="maximize"),)
    Y = rng.normal(size=(n, 1))
    df = pd.DataFrame(X, columns=[p.name for p in predictors])
    df["y"] = Y[:, 0]
    spec = StudySpec(name="nasty", predictors=predictors, responses=responses)
    return spec, df


def test_refined_candidates_respect_spec_bounds(monkeypatch):
    # Force the optimizer to return U == 1.0 everywhere (the boundary case
    # that triggers the decode overshoot); refinement must still produce
    # feasible candidate values.
    monkeypatch.setattr(
        refine_mod,
        "lbfgs_refine",
        lambda obj, starts, linear_le=None, maxiter=100, freeze=None: np.ones(
            (np.atleast_2d(starts).shape[0], np.atleast_2d(starts).shape[1])
        ),
    )
    spec, df = _nasty_bounds_study()
    ds = Dataset(spec)
    enc = Encoding(spec)
    # Map unit-box draws into the spec's real predictor ranges (validation
    # enforces [min, max] on every added run).
    for i in range(30):
        row = df.iloc[[i]].copy()
        for p in spec.predictors:
            u = float(row[p.name].iloc[0])
            row[p.name] = [p.min + u * (p.max - p.min)]
        ds.add_run(rows_to_runs(spec, row, id_prefix=f"i{i}")[0])
    train = ds.training_frame()
    y = train["y"]
    X = enc.encode_batch(train[spec.predictor_names].to_dict("records"))
    models = fit_response_models({"y": (X, y.to_numpy(dtype=float))}, random_state=0)

    cands = generate_candidates(
        spec, ds, models, n=3, n_explore=0, seed=0, encoding=enc,
        pool_method="uniform", refine_top_k=3,
    )
    assert len(cands) == 3
    for c in cands:
        for p in spec.predictors:
            v = c.values[p.name]
            assert p.min <= float(v) <= p.max, f"{p.name}={v!r} out of bounds"


def test_refined_candidates_respect_spec_bounds_real_optimizer():
    # Same contract with the real L-BFGS-B optimizer: no overshoot anywhere.
    spec, df = _nasty_bounds_study()
    ds = Dataset(spec)
    enc = Encoding(spec)
    for i in range(30):
        row = df.iloc[[i]].copy()
        for p in spec.predictors:
            u = float(row[p.name].iloc[0])
            row[p.name] = [p.min + u * (p.max - p.min)]
        ds.add_run(rows_to_runs(spec, row, id_prefix=f"i{i}")[0])
    train = ds.training_frame()
    y = train["y"]
    X = enc.encode_batch(train[spec.predictor_names].to_dict("records"))
    models = fit_response_models({"y": (X, y.to_numpy(dtype=float))}, random_state=0)

    cands = generate_candidates(
        spec, ds, models, n=3, n_explore=0, seed=0, encoding=enc,
        pool_method="uniform", refine_top_k=3,
    )
    for c in cands:
        for p in spec.predictors:
            v = c.values[p.name]
            assert p.min <= float(v) <= p.max, f"{p.name}={v!r} out of bounds"
