"""Tests for lab rounding: practical increments + post-rounding re-evaluation."""

import numpy as np
import pytest

from formulab.candidates import generate_candidates, round_to_increments
from formulab.dataset import Dataset, Run
from formulab.encoding import Encoding
from formulab.model import fit_response_models
from formulab.spec import (
    CardinalityGroup,
    CategoricalSpec,
    PredictorSpec,
    ResponseSpec,
    StudySpec,
    SumGroup,
)


def _study():
    """Two predictors in a sum group (cap 9), one response."""
    spec = StudySpec(
        name="r",
        predictors=(
            PredictorSpec(name="a", min=0.0, max=8.0),
            PredictorSpec(name="b", min=0.0, max=8.0),
        ),
        responses=(ResponseSpec(name="y"),),
        sum_groups=(SumGroup(name="g", members=("a", "b"), cap=9.0),),
    )
    ds = Dataset(spec)
    for i in range(6):
        a, b = float(i), float(2 + (i % 3))
        ds.add_run(Run(f"r{i:02d}", {"a": a, "b": b}, {"y": float(a)}))
    enc = Encoding(spec)
    X = enc.encode_batch([r.values for r in ds.runs])
    models = fit_response_models({"y": (X, np.array([r.responses["y"] for r in ds.runs]))})
    return spec, ds, enc, models


def test_round_snaps_to_grid():
    spec, _ds, _enc, _models = _study()
    row = {"a": 1.234, "b": 0.789}
    out = round_to_increments(spec, row, {"a": 0.5, "b": 0.25})
    assert abs(out["a"] / 0.5 - round(out["a"] / 0.5)) < 1e-9
    assert abs(out["b"] / 0.25 - round(out["b"] / 0.25)) < 1e-9


def test_round_clamps_to_bounds():
    spec, _ds, _enc, _models = _study()
    row = {"a": 7.99, "b": 0.1}
    out = round_to_increments(spec, row, {"a": 2.0})
    assert out["a"] <= 8.0 + 1e-9


def test_round_repairs_sum_group_cap():
    spec, _ds, _enc, _models = _study()
    # both round up -> raw sum would exceed cap 9; repair must bring it back
    row = {"a": 4.26, "b": 4.71}
    out = round_to_increments(spec, row, {"a": 0.5, "b": 0.5})
    assert out["a"] + out["b"] <= 9.0 + 1e-9


def test_round_leaves_categoricals_alone():
    spec2 = StudySpec(
        name="rc",
        predictors=(
            PredictorSpec(name="x", min=0.0, max=1.0),
            CategoricalSpec(name="s", levels=("A", "B")),
        ),
        responses=(ResponseSpec(name="y"),),
    )
    out = round_to_increments(spec2, {"x": 0.123, "s": "B"}, {"x": 0.25})
    assert out["s"] == "B"


def test_generate_candidates_rounds_and_repredicts():
    spec, ds, enc, models = _study()
    inc = {"a": 0.5, "b": 0.25}
    cands = generate_candidates(spec, ds, models, n=3, seed=7, rounding_increments=inc)
    assert len(cands) == 3
    for c in cands:
        v = c.values["a"]
        assert abs(v / 0.5 - round(v / 0.5)) < 1e-9, f"a={v} not on grid"
        w = c.values["b"]
        assert abs(w / 0.25 - round(w / 0.25)) < 1e-9, f"b={w} not on grid"
    # predictions must be re-evaluated at the rounded point: recompute and compare
    for c in cands:
        X = enc.encode_batch([c.values])
        pm, _ps = models["y"].predict(X)
        assert abs(c.predicted["y"][0] - float(pm[0])) < 1e-9


def test_no_rounding_keeps_raw_values():
    spec, ds, _enc, models = _study()
    cands = generate_candidates(spec, ds, models, n=2, seed=7)
    # without rounding, values are raw floats (not snapped to any grid) — just check feasibility
    for c in cands:
        assert 0.0 <= c.values["a"] <= 8.0
        assert c.values["a"] + c.values["b"] <= 9.0 + 1e-9


def test_rounding_filter_drops_rows_violating_cardinality():
    # off_value 5.0 lies off the 0.3 grid, so every parked member snaps to 5.1
    # and becomes active: every pool row violates max_active=1, and the
    # rounding filter must drop them all (the too-few-points guard then raises)
    spec = StudySpec(
        name="rf",
        predictors=(
            PredictorSpec(name="a", min=0.0, max=10.0, off_value=5.0),
            PredictorSpec(name="b", min=0.0, max=10.0, off_value=5.0),
        ),
        responses=(ResponseSpec(name="y"),),
        cardinality_groups=(CardinalityGroup(name="g", members=("a", "b"), max_active=1),),
    )
    ds = Dataset(spec)
    for i in range(6):
        # observed runs must satisfy the ingest gate: with off_value=5.0 and
        # max_active=1, each run keeps at most one predictor off the off-value
        if i % 2 == 0:
            vals: dict[str, float | str] = {"a": float(i), "b": 5.0}
        else:
            vals = {"a": 5.0, "b": float(i)}
        ds.add_run(Run(f"r{i:02d}", vals, {"y": float(i)}))
    enc = Encoding(spec)
    X = enc.encode_batch([r.values for r in ds.runs])
    models = fit_response_models({"y": (X, np.array([r.responses["y"] for r in ds.runs]))})
    with pytest.raises(ValueError, match="rounding increments"):
        generate_candidates(spec, ds, models, n=3, seed=7, rounding_increments={"a": 0.3, "b": 0.3})
