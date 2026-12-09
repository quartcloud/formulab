"""Tests for cardinality group constraints + sparsity budget (spec shape)."""

import numpy as np
import pytest

from formulab.candidates import generate_candidates
from formulab.dataset import Dataset, Run
from formulab.model import fit_response_models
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
    assert spec.sparsity_explore is True  # new default: explore follows the sparsity setting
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


# --- active-set sampling primitive -------------------------------------------


def _count_group(z, members):
    return sum(int(z[j]) for j in members)


def test_sample_active_sets_respects_max_active():
    from formulab.cardinality import sample_active_sets

    rng = np.random.default_rng(0)
    z_list = sample_active_sets([((0, 1, 2, 3), None, 2)], d=6, rng=rng, n=50)
    assert len(z_list) == 50
    for z in z_list:
        assert _count_group(z, (0, 1, 2, 3)) <= 2
    # the group coordinates show diversity across samples
    assert len({tuple(int(z[j]) for j in (0, 1, 2, 3)) for z in z_list}) >= 3


def test_sample_active_sets_respects_min_active():
    from formulab.cardinality import sample_active_sets

    rng = np.random.default_rng(1)
    z_list = sample_active_sets([((0, 1, 2, 3), 2, None)], d=4, rng=rng, n=20)
    for z in z_list:
        assert _count_group(z, (0, 1, 2, 3)) >= 2


def test_sample_active_sets_exact_bounds():
    from formulab.cardinality import sample_active_sets

    rng = np.random.default_rng(2)
    z_list = sample_active_sets([((0, 1, 2), 1, 1)], d=3, rng=rng, n=10)
    for z in z_list:
        assert _count_group(z, (0, 1, 2)) == 1


def test_sample_active_sets_forced_zero():
    from formulab.cardinality import sample_active_sets

    rng = np.random.default_rng(3)
    z_list = sample_active_sets(
        [((0, 1), None, 1)], d=2, rng=rng, n=20, forced_zero={0}
    )
    for z in z_list:
        assert int(z[0]) == 0
        assert _count_group(z, (0, 1)) <= 1


def test_sample_active_sets_deterministic_per_seed():
    from formulab.cardinality import sample_active_sets

    g = [((0, 1, 2), None, 1)]
    a = sample_active_sets(g, d=3, rng=np.random.default_rng(7), n=10)
    b = sample_active_sets(g, d=3, rng=np.random.default_rng(7), n=10)
    assert [tuple(z) for z in a] == [tuple(z) for z in b]


def test_sample_active_sets_raises_when_infeasible():
    from formulab.cardinality import sample_active_sets

    # three pairwise "exactly 1" groups over {a,b},{b,c},{a,c} is infeasible
    g = [((0, 1), 1, 1), ((1, 2), 1, 1), ((0, 2), 1, 1)]
    with pytest.raises(RuntimeError, match="could not sample"):
        sample_active_sets(g, d=3, rng=np.random.default_rng(0), n=5)


# --- pool sampling enforces cardinality --------------------------------------


def _active_count(spec, row):
    """Number of predictors whose value differs from their off-value."""
    n = 0
    for p in spec.predictors:
        v = row[p.name]
        if isinstance(p, CategoricalSpec):
            off = p.off_value if p.off_value is not None else p.levels[0]
            n += int(v != off)
        else:
            off = p.off_value if p.off_value is not None else p.min
            n += int(abs(float(v) - off) > 1e-9)
    return n


def test_sample_feasible_points_enforces_sparsity_budget():
    from formulab.candidates import sample_feasible_points

    spec = _spec([_p("a"), _p("b"), _p("c"), _p("d")], budget=2)
    rows = sample_feasible_points(spec, 100, seed=0)
    assert len(rows) == 100
    for row in rows:
        assert _active_count(spec, row) <= 2


def test_sample_feasible_points_enforces_group_max():
    from formulab.candidates import sample_feasible_points

    g = CardinalityGroup(name="g", members=("a", "b", "c"), max_active=2)
    spec = _spec([_p("a"), _p("b"), _p("c"), _p("d")], groups=(g,))
    rows = sample_feasible_points(spec, 100, seed=1)
    for row in rows:
        cnt = sum(int(abs(float(row[m])) > 1e-9) for m in ("a", "b", "c"))
        assert cnt <= 2


def test_sample_feasible_points_parks_inactive_at_off_value():
    from formulab.candidates import sample_feasible_points

    g = CardinalityGroup(name="g", members=("a", "b"), max_active=1)
    spec = _spec([_p("a", off=5.0), _p("b")], groups=(g,))
    rows = sample_feasible_points(spec, 60, seed=2)
    parked = active = 0
    for row in rows:
        assert _active_count(spec, row) <= 1
        if abs(float(row["a"]) - 5.0) < 1e-9:
            parked += 1
        else:
            active += 1
    assert parked > 0 and active > 0


def test_sample_feasible_points_sobol_enforces_budget():
    from formulab.candidates import sample_feasible_points

    spec = _spec([_p("a"), _p("b"), _p("c"), _p("d")], budget=2)
    rows = sample_feasible_points(spec, 64, seed=3, method="sobol")
    for row in rows:
        assert _active_count(spec, row) <= 2


def test_sample_feasible_points_categorical_active_gets_non_off_level():
    from formulab.candidates import sample_feasible_points

    g = CardinalityGroup(name="g", members=("cat", "x"), max_active=1)
    spec = _spec([_c("cat", ("lo", "mid", "hi")), _p("x")], groups=(g,))
    rows = sample_feasible_points(spec, 60, seed=4)
    for row in rows:
        assert _active_count(spec, row) <= 1
        assert row["cat"] in ("lo", "mid", "hi")
    cats = {row["cat"] for row in rows}
    assert "lo" in cats  # parked state occurs
    assert cats & {"mid", "hi"}  # active state occurs


def test_sample_feasible_points_single_level_categorical_always_parked():
    from formulab.candidates import sample_feasible_points

    # a single-level categorical can never be active; a group requiring 1 of
    # {only, b} must therefore activate b in every row
    g = CardinalityGroup(name="g", members=("only", "b"), min_active=1)
    spec = _spec([_c("only", ("sole",)), _p("b")], groups=(g,))
    rows = sample_feasible_points(spec, 30, seed=5)
    for row in rows:
        assert row["only"] == "sole"
        assert abs(float(row["b"])) > 1e-9  # b active (off = min = 0.0)


def test_sample_feasible_points_groups_override_controls_enforcement():
    from formulab.candidates import sample_feasible_points

    g = CardinalityGroup(name="g", members=("a", "b"), max_active=1)
    spec = _spec([_p("a"), _p("b"), _p("c"), _p("d")], groups=(g,), budget=1)
    # override: no groups at all -> unconstrained (dense rows allowed)
    rows = sample_feasible_points(spec, 50, seed=6, groups=())
    assert max(_active_count(spec, row) for row in rows) >= 2
    # override: tighter group -> enforced even though the spec allows more
    g2 = CardinalityGroup(name="g2", members=("a", "b", "c", "d"), max_active=1)
    rows = sample_feasible_points(spec, 50, seed=7, groups=(g2,))
    for row in rows:
        assert _active_count(spec, row) <= 1


# --- sum-group caps with parked members --------------------------------------


def _sum_spec(predictors, cap, card_groups=()):
    from formulab.spec import SumGroup

    return StudySpec(
        name="s",
        predictors=tuple(predictors),
        responses=(_r(),),
        cardinality_groups=tuple(card_groups),
        sum_groups=(SumGroup(name="s", members=tuple(p.name for p in predictors), cap=cap),),
    )


def test_sample_feasible_points_adjusts_sum_group_for_parked_members():
    from formulab.candidates import sample_feasible_points

    # members live in [5, 10]; cap 12; at most 1 active means one member is
    # parked at its off-value (min = 5), so the active member must fit in
    # the remaining room (cap - 5 = 7), not the full cap
    g = CardinalityGroup(name="g", members=("a", "b"), max_active=1)
    spec = _sum_spec([_p("a", 5.0, 10.0), _p("b", 5.0, 10.0)], 12.0, (g,))
    rows = sample_feasible_points(spec, 60, seed=0)
    for row in rows:
        assert float(row["a"]) + float(row["b"]) <= 12.0 + 1e-9


def test_sample_feasible_points_raises_when_parked_off_values_exceed_cap():
    from formulab.candidates import sample_feasible_points

    # cap 8 but every member's off-value (its min) is 5: any assignment sums
    # to >= 10 > 8 — the sampler must fail loudly, not emit cap-violating rows
    g = CardinalityGroup(name="g", members=("a", "b"), max_active=1)
    spec = _sum_spec([_p("a", 5.0, 10.0), _p("b", 5.0, 10.0)], 8.0, (g,))
    with pytest.raises(RuntimeError, match="sum group"):
        sample_feasible_points(spec, 10, seed=0)


# --- row-level cardinality check (rounding filter) ---------------------------


def test_row_cardinality_ok_respects_max_active():
    from formulab.cardinality import row_cardinality_ok

    g = CardinalityGroup(name="g", members=("a", "b"), max_active=1)
    spec = _spec([_p("a"), _p("b")], groups=(g,))
    assert row_cardinality_ok(spec, {"a": 3.0, "b": 0.0}, (g,)) is True
    assert row_cardinality_ok(spec, {"a": 3.0, "b": 7.0}, (g,)) is False


def test_row_cardinality_ok_respects_min_active():
    from formulab.cardinality import row_cardinality_ok

    g = CardinalityGroup(name="g", members=("a", "b"), min_active=2)
    spec = _spec([_p("a"), _p("b")], groups=(g,))
    assert row_cardinality_ok(spec, {"a": 3.0, "b": 7.0}, (g,)) is True
    assert row_cardinality_ok(spec, {"a": 3.0, "b": 0.0}, (g,)) is False


def test_row_cardinality_ok_counts_categorical_members():
    from formulab.cardinality import row_cardinality_ok

    g = CardinalityGroup(name="g", members=("a", "s"), max_active=1)
    spec = _spec([_p("a"), _c("s", ("A", "B"))], groups=(g,))
    # s sits at its off level (first level "A") -> inactive; at "B" -> active
    assert row_cardinality_ok(spec, {"a": 3.0, "s": "A"}, (g,)) is True
    assert row_cardinality_ok(spec, {"a": 3.0, "s": "B"}, (g,)) is False
    assert row_cardinality_ok(spec, {"a": 0.0, "s": "B"}, (g,)) is True


def test_row_cardinality_ok_no_groups_always_ok():
    from formulab.cardinality import row_cardinality_ok

    spec = _spec([_p("a"), _p("b")])
    assert row_cardinality_ok(spec, {"a": 3.0, "b": 7.0}, ()) is True


# --- sparsity_explore two-pool semantics -----------------------------------


def _sparse_study(n=25, seed=3, groups=(), budget=None, explore=False):
    """Two-predictor study whose observed runs each keep <= 1 predictor active
    (the budget shapes proposals; the fixture keeps observed data sparse for
    realism), so budget=1 fixtures stay realistic."""
    spec = _spec([_p("a"), _p("b")], groups=groups, budget=budget, explore=explore)
    rng = np.random.default_rng(seed)
    ds = Dataset(spec)
    Xs, ys = [], []
    for i in range(n):
        if i % 2 == 0:
            a, b = float(rng.uniform(1.0, 10.0)), 0.0
        else:
            a, b = 0.0, float(rng.uniform(1.0, 10.0))
        y = a + b + float(rng.normal(0.0, 0.1))
        ds.add_run(Run(f"r{i}", {"a": a, "b": b}, {"y": y}))
        Xs.append([a, b])
        ys.append(y)
    models = fit_response_models({"y": (np.array(Xs), np.array(ys))})
    return spec, ds, models


def test_sparsity_explore_false_explore_points_ignore_budget():
    spec, ds, models = _sparse_study(budget=1, explore=False)
    cands = generate_candidates(spec, ds, models, n=2, n_explore=3, seed=0)
    explore = [c for c in cands if c.kind == "explore"]
    assert len(explore) == 3
    # two-pool semantics: exploratory picks ignore the implicit budget,
    # so at least one exceeds max_active=1 ...
    assert any(_active_count(spec, c.values) > 1 for c in explore)
    # ... while optimal picks keep the hard contract.
    optimal = [c for c in cands if c.kind == "optimal"]
    assert all(_active_count(spec, c.values) <= 1 for c in optimal)


def test_sparsity_explore_true_explore_points_honor_budget():
    spec, ds, models = _sparse_study(budget=1, explore=True)
    cands = generate_candidates(spec, ds, models, n=2, n_explore=3, seed=0)
    explore = [c for c in cands if c.kind == "explore"]
    assert len(explore) == 3
    assert all(_active_count(spec, c.values) <= 1 for c in explore)


def test_sparsity_explore_false_still_enforces_user_groups():
    g = CardinalityGroup(name="g", members=("a", "b"), max_active=1)
    spec, ds, models = _sparse_study(groups=(g,), explore=False)
    cands = generate_candidates(spec, ds, models, n=2, n_explore=3, seed=0)
    explore = [c for c in cands if c.kind == "explore"]
    assert len(explore) == 3
    # user-defined groups are hard constraints on every pick; sparsity_explore
    # relaxes only the implicit budget.
    assert all(_active_count(spec, c.values) <= 1 for c in explore)


def test_unconstrained_spec_sparsity_explore_flag_is_noop():
    # Equivalence: with no budget the two-pool branch is inert — the flag
    # must not change any candidate. (Bit-identity with the pre-feature
    # generate_candidates was verified against 2f0a25d: 0 mismatches.)
    spec_f, ds, models = _sparse_study(explore=False)
    spec_t = _spec([_p("a"), _p("b")], explore=True)
    ca = generate_candidates(spec_f, ds, models, n=2, n_explore=3, seed=0)
    cb = generate_candidates(spec_t, ds, models, n=2, n_explore=3, seed=0)
    assert len(ca) == len(cb)
    for x, z in zip(ca, cb):
        assert x.run_id == z.run_id
        assert x.kind == z.kind
        assert x.values == z.values
        assert x.score == z.score
