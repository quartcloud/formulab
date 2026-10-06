"""Tests for categorical predictor support (spec + dataset validation)."""

import pytest

from formulab.dataset import Dataset, Run
from formulab.spec import CategoricalSpec, PredictorSpec, ResponseSpec, StudySpec


def test_categorical_spec_requires_levels():
    with pytest.raises(ValueError, match="levels"):
        CategoricalSpec(name="supplier")
    with pytest.raises(ValueError, match="duplicate"):
        CategoricalSpec(name="s", levels=("a", "b", "a"))


def test_categorical_spec_rejects_min_max_usage():
    # categorical predictors have no numeric bounds
    c = CategoricalSpec(name="supplier", levels=("A", "B"))
    assert not hasattr(c, "min") or getattr(c, "min", None) is None


def test_study_with_mixed_predictors():
    spec = StudySpec(
        name="mix",
        predictors=(
            PredictorSpec(name="x", min=0.0, max=1.0),
            CategoricalSpec(name="supplier", levels=("A", "B", "C")),
        ),
        responses=(ResponseSpec(name="y"),),
    )
    assert spec.predictor_names == ["x", "supplier"]
    assert set(spec.categorical_names) == {"supplier"}
    assert set(spec.continuous_names) == {"x"}


def test_sum_group_categorical_member_rejected():
    from formulab.spec import SumGroup

    with pytest.raises(ValueError, match="categorical"):
        StudySpec(
            name="bad",
            predictors=(
                PredictorSpec(name="a", min=0.0, max=10.0),
                CategoricalSpec(name="s", levels=("A", "B")),
            ),
            responses=(ResponseSpec(name="y"),),
            sum_groups=(SumGroup(name="g", members=("a", "s"), cap=5.0),),
        )


def test_dataset_accepts_valid_categorical_value():
    spec = StudySpec(
        name="mix",
        predictors=(
            PredictorSpec(name="x", min=0.0, max=1.0),
            CategoricalSpec(name="supplier", levels=("A", "B")),
        ),
        responses=(ResponseSpec(name="y"),),
    )
    ds = Dataset(spec)
    ds.add_run(Run("r1", {"x": 0.5, "supplier": "A"}, {"y": 1.0}))


def test_dataset_rejects_unknown_level():
    spec = StudySpec(
        name="mix",
        predictors=(CategoricalSpec(name="s", levels=("A", "B")),),
        responses=(ResponseSpec(name="y"),),
    )
    ds = Dataset(spec)
    with pytest.raises(ValueError, match="level"):
        ds.add_run(Run("r1", {"s": "Z"}, {"y": 1.0}))


def test_dataset_rejects_numeric_for_categorical():
    spec = StudySpec(
        name="mix",
        predictors=(CategoricalSpec(name="s", levels=("A", "B")),),
        responses=(ResponseSpec(name="y"),),
    )
    ds = Dataset(spec)
    with pytest.raises(ValueError, match="level"):
        ds.add_run(Run("r1", {"s": 3.0}, {"y": 1.0}))


def test_ordered_categorical_spec():
    c = CategoricalSpec(name="temp", levels=("low", "med", "high"), ordered=True)
    assert c.ordered is True
