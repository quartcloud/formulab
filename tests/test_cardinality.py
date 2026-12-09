"""Tests for cardinality group constraints + sparsity budget (spec shape)."""

import pytest

from formulab.spec import (
    CardinalityGroup,
    CategoricalSpec,
    PredictorSpec,
    ResponseSpec,
    StudySpec,
)


def _p(name, lo=0.0, hi=10.0, off=None):
    return PredictorSpec(name=name, min=lo, max=hi, off_value=off)


def _c(name, levels, off=None):
    return CategoricalSpec(name=name, levels=tuple(levels), off_value=off)


def _r(name="y"):
    return ResponseSpec(name=name)


def _spec(predictors, groups=(), budget=None, explore=False):
    return StudySpec(
        name="s",
        predictors=tuple(predictors),
        responses=(_r(),),
        cardinality_groups=tuple(groups),
        sparsity_budget=budget,
        sparsity_explore=explore,
    )


# --- CardinalityGroup shape validation ----------------------------------


def test_cardinality_group_accepts_max_only():
    g = CardinalityGroup(name="g", members=("a", "b"), max_active=2)
    assert g.name == "g"
    assert g.members == ("a", "b")
    assert g.max_active == 2
    assert g.min_active is None


def test_cardinality_group_accepts_exact_via_min_eq_max():
    g = CardinalityGroup(name="g", members=("a", "b", "c"), min_active=1, max_active=1)
    assert (g.min_active, g.max_active) == (1, 1)


def test_cardinality_group_rejects_min_above_max():
    with pytest.raises(ValueError, match="min_active"):
        CardinalityGroup(name="g", members=("a", "b"), min_active=2, max_active=1)


def test_cardinality_group_allows_max_above_group_size_as_noop():
    # "at most 5 of these 2" is a no-op constraint; it must not error
    # (same semantics as sparsity_budget >= n_predictors)
    g = CardinalityGroup(name="g", members=("a", "b"), max_active=5)
    assert g.max_active == 5


def test_cardinality_group_rejects_min_above_group_size():
    with pytest.raises(ValueError, match="min_active"):
        CardinalityGroup(name="g", members=("a", "b"), min_active=3)


def test_cardinality_group_rejects_negative_max():
    with pytest.raises(ValueError, match="max_active"):
        CardinalityGroup(name="g", members=("a",), max_active=-1)


def test_cardinality_group_rejects_negative_min():
    with pytest.raises(ValueError, match="min_active"):
        CardinalityGroup(name="g", members=("a",), min_active=-1)


def test_cardinality_group_requires_at_least_one_bound():
    with pytest.raises(ValueError, match="bound"):
        CardinalityGroup(name="g", members=("a", "b"))


def test_cardinality_group_rejects_empty_members():
    with pytest.raises(ValueError, match="member"):
        CardinalityGroup(name="g", members=())


def test_cardinality_group_rejects_duplicate_members():
    with pytest.raises(ValueError, match="member"):
        CardinalityGroup(name="g", members=("a", "a"), max_active=1)


# --- StudySpec-level validation ------------------------------------------


def test_study_rejects_unknown_cardinality_member():
    with pytest.raises(ValueError, match="member"):
        _spec([_p("a")], groups=[CardinalityGroup(name="g", members=("a", "ghost"), max_active=1)])


def test_study_rejects_duplicate_cardinality_group_names():
    g1 = CardinalityGroup(name="g", members=("a",), max_active=1)
    g2 = CardinalityGroup(name="g", members=("b",), max_active=1)
    with pytest.raises(ValueError, match="group name"):
        _spec([_p("a"), _p("b")], groups=[g1, g2])


def test_study_rejects_sparsity_budget_below_one():
    with pytest.raises(ValueError, match="budget"):
        _spec([_p("a")], budget=0)


def test_study_rejects_negative_sparsity_budget():
    with pytest.raises(ValueError, match="budget"):
        _spec([_p("a")], budget=-3)


def test_study_accepts_sparsity_budget_at_least_one():
    spec = _spec([_p("a"), _p("b")], budget=1)
    assert spec.sparsity_budget == 1


def test_study_accepts_sparsity_budget_above_predictor_count():
    # budget >= n_predictors is a no-op constraint; it must not error
    spec = _spec([_p("a"), _p("b")], budget=5)
    assert spec.sparsity_budget == 5


# --- off-value validation ------------------------------------------------


def test_predictor_rejects_off_value_out_of_bounds():
    with pytest.raises(ValueError, match="off_value"):
        PredictorSpec(name="a", min=0.0, max=10.0, off_value=20.0)


def test_predictor_accepts_off_value_within_bounds():
    p = PredictorSpec(name="a", min=0.0, max=10.0, off_value=5.0)
    assert p.off_value == 5.0


def test_categorical_rejects_unknown_off_value():
    with pytest.raises(ValueError, match="off_value"):
        CategoricalSpec(name="c", levels=("x", "y"), off_value="ghost")


def test_categorical_accepts_level_as_off_value():
    c = CategoricalSpec(name="c", levels=("x", "y"), off_value="y")
    assert c.off_value == "y"


# --- effective constraint view ------------------------------------------------


def test_effective_groups_empty_without_constraints():
    spec = _spec([_p("a")])
    assert spec.effective_cardinality_groups == ()


def test_effective_groups_append_budget_group_over_all_predictors():
    spec = _spec([_p("a"), _p("b")], budget=1)
    eff = spec.effective_cardinality_groups
    assert len(eff) == 1
    g = eff[0]
    assert g.max_active == 1
    assert g.min_active is None
    assert set(g.members) == {"a", "b"}


def test_effective_groups_concatenate_user_groups_and_budget():
    g = CardinalityGroup(name="g", members=("a", "b"), max_active=1)
    spec = _spec([_p("a"), _p("b"), _p("c")], groups=[g], budget=2)
    eff = spec.effective_cardinality_groups
    assert len(eff) == 2
    assert eff[0].name == "g"
    assert eff[1].max_active == 2
    assert set(eff[1].members) == {"a", "b", "c"}

# --- joint feasibility (conflicting groups rejected at spec validation) -------


def test_jointly_infeasible_groups_rejected_at_construction():
    # each "exactly 1" group is individually feasible; together they force
    # 2*(a+b+c) = 3, which has no 0/1 solution
    g1 = CardinalityGroup(name="g1", members=("a", "b"), min_active=1, max_active=1)
    g2 = CardinalityGroup(name="g2", members=("b", "c"), min_active=1, max_active=1)
    g3 = CardinalityGroup(name="g3", members=("a", "c"), min_active=1, max_active=1)
    with pytest.raises(ValueError, match="infeasible"):
        _spec([_p("a"), _p("b"), _p("c")], groups=[g1, g2, g3])


def test_feasible_multiple_groups_accepted():
    g1 = CardinalityGroup(name="expensive", members=("a", "b", "c"), max_active=1)
    g2 = CardinalityGroup(name="solvents", members=("a", "b"), min_active=1, max_active=1)
    spec = _spec([_p("a"), _p("b"), _p("c")], groups=[g1, g2])
    assert len(spec.effective_cardinality_groups) == 2


def test_budget_conflicting_with_group_rejected():
    # budget 1 + "exactly 3 of {a,b,c}" cannot both hold
    g = CardinalityGroup(name="g", members=("a", "b", "c"), min_active=3, max_active=3)
    with pytest.raises(ValueError, match="infeasible"):
        _spec([_p("a"), _p("b"), _p("c")], groups=[g], budget=1)


def test_single_level_categorical_cannot_satisfy_min_active():
    # a single-level categorical is always parked -> can never count as active
    cat = CategoricalSpec(name="c1", levels=("only",))
    g = CardinalityGroup(name="g", members=("c1", "b"), min_active=2, max_active=2)
    with pytest.raises(ValueError, match="infeasible"):
        _spec([cat, _p("b")], groups=[g])


def test_max_zero_group_parks_members_and_stays_feasible():
    # "at most 0 of {a,b}" forces both parked; "exactly 1 of {a,b,c}" then
    # requires c active — jointly feasible
    g1 = CardinalityGroup(name="g1", members=("a", "b"), max_active=0)
    g2 = CardinalityGroup(name="g2", members=("a", "b", "c"), min_active=1, max_active=1)
    spec = _spec([_p("a"), _p("b"), _p("c")], groups=[g1, g2])
    assert len(spec.effective_cardinality_groups) == 2


def test_overlapping_groups_with_shared_predictor_feasible():
    # predictor 'a' belongs to both groups; activating it counts toward each
    g1 = CardinalityGroup(name="g1", members=("a", "b"), max_active=1)
    g2 = CardinalityGroup(name="g2", members=("a", "c"), max_active=1)
    spec = _spec([_p("a"), _p("b"), _p("c")], groups=[g1, g2])
    assert len(spec.effective_cardinality_groups) == 2


# --- dict / store round-trip ------------------------------------------------


def test_spec_dict_roundtrip_carries_cardinality_fields():
    from formulab.spec import spec_from_dict, spec_to_dict

    g = CardinalityGroup(name="g", members=("a", "c"), min_active=1, max_active=1)
    spec = StudySpec(
        name="rt",
        predictors=(
            PredictorSpec(name="a", min=0.0, max=5.0, off_value=1.0),
            CategoricalSpec(name="c", levels=("lo", "hi"), off_value="hi"),
        ),
        responses=(ResponseSpec(name="y"),),
        cardinality_groups=(g,),
        sparsity_budget=1,
        sparsity_explore=True,
    )
    assert spec_from_dict(spec_to_dict(spec)) == spec


def test_spec_dict_roundtrip_omits_nothing_critical():
    # min_active=None must survive the round trip as None (not 0, not missing)
    from formulab.spec import spec_from_dict, spec_to_dict

    g = CardinalityGroup(name="g", members=("a", "b"), max_active=2)
    spec = StudySpec(
        name="rt",
        predictors=(
            PredictorSpec(name="a", min=0.0, max=1.0),
            PredictorSpec(name="b", min=0.0, max=1.0),
        ),
        responses=(ResponseSpec(name="y"),),
        cardinality_groups=(g,),
    )
    restored = spec_from_dict(spec_to_dict(spec))
    assert restored.cardinality_groups[0].min_active is None
    assert restored.cardinality_groups[0].max_active == 2
    assert restored.sparsity_budget is None


def test_spec_from_dict_tolerates_missing_cardinality_keys():
    # old-format spec files (pre-cardinality) must load with safe defaults
    from formulab.spec import spec_from_dict

    d = {
        "name": "old",
        "predictors": [{"name": "a", "min": 0, "max": 1}],
        "responses": [{"name": "y"}],
    }
    spec = spec_from_dict(d)
    assert spec.cardinality_groups == ()
    assert spec.sparsity_budget is None
    assert spec.sparsity_explore is False
    assert spec.predictors[0].off_value is None


def test_store_roundtrip_carries_cardinality_fields(tmp_path, monkeypatch):
    from formulab import store

    monkeypatch.setenv("FORMULAB_HOME", str(tmp_path))
    g = CardinalityGroup(name="g", members=("a",), max_active=1)
    spec = StudySpec(
        name="st",
        predictors=(PredictorSpec(name="a", min=0.0, max=1.0),),
        responses=(ResponseSpec(name="y"),),
        cardinality_groups=(g,),
        sparsity_budget=1,
    )
    store.create_study("st", spec)
    assert store.load_spec("st") == spec
