"""Tests for formulab.spec — predictor/response/sum-group specifications."""

import pytest

from formulab.spec import PredictorSpec, ResponseSpec, StudySpec, SumGroup


def _predictor(name="a", lo=0.0, hi=10.0):
    return PredictorSpec(name=name, min=lo, max=hi)


def _response(name="y1"):
    return ResponseSpec(name=name)


def test_valid_spec_builds_and_lookups_work():
    spec = StudySpec(
        name="study",
        predictors=(_predictor("a"), _predictor("b")),
        responses=(_response("y1"),),
    )
    assert spec.predictor_names == ["a", "b"]
    assert spec.response_names == ["y1"]
    assert spec.predictor("a").max == 10.0


def test_predictor_requires_min_below_max():
    with pytest.raises(ValueError, match="min"):
        PredictorSpec(name="a", min=5.0, max=2.0)


def test_study_rejects_duplicate_predictor_names():
    with pytest.raises(ValueError, match="predictor"):
        StudySpec(
            name="s",
            predictors=(_predictor("a"), _predictor("a")),
            responses=(_response(),),
        )


def test_study_rejects_duplicate_response_names():
    with pytest.raises(ValueError, match="response"):
        StudySpec(
            name="s",
            predictors=(_predictor("a"),),
            responses=(_response("y1"), _response("y1")),
        )


def test_study_requires_at_least_one_predictor_and_response():
    with pytest.raises(ValueError):
        StudySpec(name="s", predictors=(), responses=(_response(),))
    with pytest.raises(ValueError):
        StudySpec(name="s", predictors=(_predictor("a"),), responses=())


def test_sum_group_unknown_member_rejected():
    with pytest.raises(ValueError, match="member"):
        StudySpec(
            name="s",
            predictors=(_predictor("a"),),
            responses=(_response(),),
            sum_groups=(SumGroup(name="g", members=("b",), cap=5.0),),
        )


def test_sum_group_duplicate_member_rejected():
    with pytest.raises(ValueError, match="member"):
        StudySpec(
            name="s",
            predictors=(_predictor("a"), _predictor("b")),
            responses=(_response(),),
            sum_groups=(SumGroup(name="g", members=("a", "a"), cap=5.0),),
        )


def test_sum_group_requires_positive_cap():
    with pytest.raises(ValueError, match="cap"):
        StudySpec(
            name="s",
            predictors=(_predictor("a"), _predictor("b")),
            responses=(_response(),),
            sum_groups=(SumGroup(name="g", members=("a", "b"), cap=0.0),),
        )


def test_response_rejects_unknown_direction():
    with pytest.raises(ValueError, match="direction"):
        ResponseSpec(name="y1", direction="sideways")


def test_response_rejects_unknown_role():
    with pytest.raises(ValueError, match="role"):
        ResponseSpec(name="y1", role="vibe")
