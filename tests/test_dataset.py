"""Tests for formulab.dataset — runs, validation against a StudySpec."""

import math

import pytest

from formulab.dataset import Dataset, Run
from formulab.spec import PredictorSpec, ResponseSpec, StudySpec, SumGroup


@pytest.fixture()
def spec():
    return StudySpec(
        name="s",
        predictors=(
            PredictorSpec(name="a", min=0.0, max=10.0),
            PredictorSpec(name="b", min=0.0, max=10.0),
        ),
        responses=(
            ResponseSpec(name="y1"),
            ResponseSpec(name="y2"),
        ),
        sum_groups=(SumGroup(name="g", members=("a", "b"), cap=8.0),),
    )


def _run(run_id, a, b, y1=1.0, y2=None):
    return Run(
        run_id=run_id,
        values={"a": a, "b": b},
        responses={"y1": y1, "y2": y2},
    )


def test_add_run_and_frame_roundtrip(spec):
    ds = Dataset(spec)
    ds.add_run(_run("r1", 3.0, 4.0, y1=5.5, y2=7.25))
    frame = ds.to_frame()
    assert list(frame.index) == ["r1"]
    assert list(frame.columns) == ["a", "b", "y1", "y2"]
    assert frame.loc["r1", "a"] == 3.0
    assert frame.loc["r1", "y2"] == 7.25


def test_missing_individual_response_becomes_nan(spec):
    ds = Dataset(spec)
    ds.add_run(_run("r1", 3.0, 4.0))  # y2 missing
    assert math.isnan(ds.to_frame().loc["r1", "y2"])


def test_out_of_bounds_value_rejected(spec):
    ds = Dataset(spec)
    with pytest.raises(ValueError, match="a"):
        ds.add_run(_run("r1", 11.0, 4.0))


def test_sum_group_violation_recorded_silently(spec):
    # Chris 2026-12-09: sum-group caps are input constraints on proposals,
    # not a validation layer over observed data — violations record silently.
    ds = Dataset(spec)
    ds.add_run(_run("r1", 5.0, 4.0))  # sums to 9 > cap 8
    assert len(ds.runs) == 1


def test_duplicate_run_id_rejected(spec):
    ds = Dataset(spec)
    ds.add_run(_run("r1", 3.0, 4.0))
    with pytest.raises(ValueError, match="duplicate"):
        ds.add_run(_run("r1", 1.0, 2.0))


def test_unknown_predictor_key_rejected(spec):
    ds = Dataset(spec)
    bad = Run(run_id="r1", values={"a": 3.0, "c": 4.0}, responses={"y1": 1.0})
    with pytest.raises(ValueError, match="unknown predictor"):
        ds.add_run(bad)


def test_completed_run_needs_at_least_one_response(spec):
    ds = Dataset(spec)
    bad = Run(run_id="r1", values={"a": 3.0, "b": 4.0}, responses={})
    with pytest.raises(ValueError, match="response"):
        ds.add_run(bad)


def test_training_frame_drops_rows_with_no_responses(spec):
    ds = Dataset(spec)
    ds.add_run(_run("r1", 3.0, 4.0))
    failed = Run(
        run_id="r2", values={"a": 1.0, "b": 1.0}, responses={}, status="failed"
    )
    ds.add_run(failed)
    train = ds.training_frame()
    assert list(train.index) == ["r1"]


def _card_spec(**kw):
    predictors = (
        PredictorSpec(name="a", min=0.0, max=10.0),
        PredictorSpec(name="b", min=0.0, max=10.0),
    )
    return StudySpec(
        name="s",
        predictors=predictors,
        responses=(ResponseSpec(name="y1"),),
        **kw,
    )


def test_cardinality_violation_recorded_silently():
    # Chris 2026-12-09: cardinality groups constrain proposals only —
    # observed runs that violate them record silently, no ingest rejection.
    from formulab.spec import CardinalityGroup

    spec = _card_spec(cardinality_groups=(CardinalityGroup(name="g", members=("a", "b"), max_active=1),))
    ds = Dataset(spec)
    ds.add_run(_run("r1", 3.0, 4.0))  # both active -> exceeds max_active=1
    assert len(ds.runs) == 1


def test_cardinality_conforming_run_accepted():
    from formulab.spec import CardinalityGroup

    spec = _card_spec(cardinality_groups=(CardinalityGroup(name="g", members=("a", "b"), max_active=1),))
    ds = Dataset(spec)
    ds.add_run(_run("r1", 3.0, 0.0))  # b parked at off-value (min=0) -> one active
    assert len(ds.runs) == 1


def test_min_active_violation_recorded_silently():
    # Chris 2026-12-09: min_active is likewise proposal-only.
    from formulab.spec import CardinalityGroup

    spec = _card_spec(cardinality_groups=(CardinalityGroup(name="g", members=("a", "b"), min_active=2),))
    ds = Dataset(spec)
    ds.add_run(_run("r1", 3.0, 0.0))  # only one active -> below min_active=2
    assert len(ds.runs) == 1


def test_sparsity_budget_violation_recorded_silently():
    # Chris 2026-12-09: the budget shapes proposals, not observed data.
    spec = _card_spec(sparsity_budget=1)
    ds = Dataset(spec)
    ds.add_run(_run("r1", 3.0, 4.0))  # two active > budget 1
    assert len(ds.runs) == 1
