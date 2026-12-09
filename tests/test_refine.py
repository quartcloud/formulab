"""Tests for formulab.refine — L-BFGS-B acquisition refinement (Phase 4.5).

Contract:
    lbfgs_refine(objective, starts, linear_le=None, maxiter=100, freeze=None)
        -> np.ndarray

    * objective: callable (m, d) -> (m,), higher is better, vectorized
    * starts: (k, d) points in the unit box [0, 1]^d
    * linear_le: sequence of (weights, limit); each constrains w·u <= limit,
      enforced with a quadratic penalty (the optimizer sees a smooth surface)
    * freeze: optional boolean mask, (d,) broadcast or (k, d) per-row; frozen
      coordinates are pinned at their start value via degenerate bounds
    * returns one refined point per start, inside the box, deterministic

Refinement is a polish step only: the sampling pool remains the global
explorer, so every refined value must be >= its start (monotonicity).
"""

import numpy as np

from formulab.refine import lbfgs_refine


def _bowl(U):
    """Concave quadratic bowl: unique maximum at u == 0.3 per dimension."""
    U = np.atleast_2d(np.asarray(U, dtype=float))
    return -((U - 0.3) ** 2).sum(axis=1)


def _rastrigin_neg(U):
    """Negated Rastrigin centered at 0.5: many local maxima, global at 0.5."""
    U = np.atleast_2d(np.asarray(U, dtype=float))
    V = U - 0.5
    d = U.shape[1]
    return -(10.0 * d + (V ** 2).sum(axis=1) - 10.0 * np.cos(2 * np.pi * V).sum(axis=1))


def test_refine_finds_bowl_optimum():
    starts = np.random.default_rng(0).random((6, 4))
    out = lbfgs_refine(_bowl, starts)
    assert out.shape == starts.shape
    assert np.allclose(out, 0.3, atol=1e-3)


def test_refine_stays_inside_box_and_is_monotonic():
    starts = np.random.default_rng(1).random((8, 6))
    out = lbfgs_refine(_rastrigin_neg, starts)
    assert out.shape == starts.shape
    assert np.all(out >= -1e-12) and np.all(out <= 1.0 + 1e-12)
    # polish never degrades a start (per-start monotonicity)
    assert np.all(_rastrigin_neg(out) >= _rastrigin_neg(starts) - 1e-9)


def test_refine_enforces_linear_constraints():
    """Maximize sum(u) subject to sum(u) <= 1: optimum sits on the surface."""
    def obj(U):
        U = np.atleast_2d(np.asarray(U, dtype=float))
        return U.sum(axis=1)

    starts = np.random.default_rng(2).random((5, 3)) * 0.9 + 0.05
    out = lbfgs_refine(obj, starts, linear_le=[(np.ones(3), 1.0)])
    sums = out.sum(axis=1)
    assert np.all(sums <= 1.0 + 1e-6)          # constraint respected
    assert np.all(sums >= 1.0 - 1e-3)          # penalty drives it to the surface


def test_refine_is_deterministic():
    starts = np.random.default_rng(3).random((4, 5))
    a = lbfgs_refine(_rastrigin_neg, starts)
    b = lbfgs_refine(_rastrigin_neg, starts)
    assert np.array_equal(a, b)


def test_refine_handles_single_start():
    out = lbfgs_refine(_bowl, np.array([[0.9, 0.1, 0.5, 0.7]]))
    assert out.shape == (1, 4)
    assert np.allclose(out, 0.3, atol=1e-3)


# --------------------------------------------------------------------------- #
# integration: generate_candidates(..., refine_top_k=...)
# --------------------------------------------------------------------------- #


def _quad_dataset(n=20, seed=7):
    from formulab.dataset import Dataset, Run
    from formulab.spec import PredictorSpec, ResponseSpec, StudySpec

    spec = StudySpec(
        name="s",
        predictors=(
            PredictorSpec(name="a", min=0.0, max=10.0),
            PredictorSpec(name="b", min=0.0, max=10.0),
        ),
        responses=(ResponseSpec(name="y"),),
    )
    rng = np.random.default_rng(seed)
    ds = Dataset(spec)
    for i in range(n):
        a = float(rng.uniform(0.0, 10.0))
        b = float(rng.uniform(0.0, 10.0))
        y = float(-((a - 7.0) ** 2 + (b - 3.0) ** 2) + rng.normal(0.0, 1.0))
        ds.add_run(Run(f"r{i:03d}", {"a": a, "b": b}, {"y": y}))
    return spec, ds


def test_generate_candidates_refine_top_k_is_deterministic_and_feasible():
    from formulab.candidates import generate_candidates
    from formulab.model import fit_response_models

    spec, ds = _quad_dataset()
    frame = ds.training_frame()
    models = fit_response_models(
        {"y": (frame[["a", "b"]].to_numpy(float), frame["y"].to_numpy(float))},
        random_state=0,
    )
    c1 = generate_candidates(spec, ds, models, n=3, seed=0, refine_top_k=4)
    c2 = generate_candidates(spec, ds, models, n=3, seed=0, refine_top_k=4)
    assert [c.values for c in c1] == [c.values for c in c2]
    for c in c1:
        assert 0.0 <= c.values["a"] <= 10.0
        assert 0.0 <= c.values["b"] <= 10.0


def test_generate_candidates_refine_top_k_never_lowers_best_score():
    """Refinement enlarges the acquisition pool, so the best selected EI
    score can only improve (superset argmax), never worsen."""
    from formulab.candidates import generate_candidates
    from formulab.model import fit_response_models

    spec, ds = _quad_dataset(n=25, seed=11)
    frame = ds.training_frame()
    models = fit_response_models(
        {"y": (frame[["a", "b"]].to_numpy(float), frame["y"].to_numpy(float))},
        random_state=0,
    )
    base = generate_candidates(spec, ds, models, n=3, seed=0, refine_top_k=0)
    refined = generate_candidates(spec, ds, models, n=3, seed=0, refine_top_k=4)
    assert max(c.score for c in refined) >= max(c.score for c in base) - 1e-9


# --------------------------------------------------------------------------- #
# cardinality: refinement must preserve the active set (freeze + post-check)
# --------------------------------------------------------------------------- #


def test_refine_freeze_holds_parked_coords():
    """freeze mask pins frozen coordinates at their start value exactly;
    free coordinates still optimize to the bowl's interior optimum."""
    starts = np.array([[0.9, 0.1], [0.1, 0.9]])
    freeze = np.array([[True, False], [False, True]])
    out = lbfgs_refine(_bowl, starts, freeze=freeze)
    assert np.allclose(out[0, 0], 0.9, atol=1e-12)
    assert np.allclose(out[1, 1], 0.9, atol=1e-12)
    assert np.allclose(out[0, 1], 0.3, atol=1e-3)
    assert np.allclose(out[1, 0], 0.3, atol=1e-3)


def _card_bowl_dataset(seed=7, n=20):
    """max_active=1 study: alternate which predictor is parked at 0.0."""
    from formulab.dataset import Dataset, Run
    from formulab.spec import CardinalityGroup, PredictorSpec, ResponseSpec, StudySpec

    spec = StudySpec(
        name="maxact",
        predictors=(
            PredictorSpec(name="a", min=0.0, max=10.0),
            PredictorSpec(name="b", min=0.0, max=10.0),
        ),
        responses=(ResponseSpec(name="y"),),
        cardinality_groups=(
            CardinalityGroup(name="pool", members=("a", "b"), max_active=1),
        ),
    )
    rng = np.random.default_rng(seed)
    ds = Dataset(spec)
    for i in range(n):
        if i % 2 == 0:
            vals = {"a": float(rng.uniform(1.0, 9.0)), "b": 0.0}
        else:
            vals = {"a": 0.0, "b": float(rng.uniform(1.0, 9.0))}
        y = float(-((vals["a"] - 7.0) ** 2 + (vals["b"] - 3.0) ** 2))
        ds.add_run(Run(f"r{i:03d}", vals, {"y": y}))
    return spec, ds


def test_refined_candidates_respect_max_active_group():
    """refine_top_k must never move a parked coordinate: every refined
    candidate still satisfies the max_active=1 group."""
    from formulab.candidates import generate_candidates
    from formulab.cardinality import row_cardinality_ok
    from formulab.model import fit_response_models

    spec, ds = _card_bowl_dataset()
    frame = ds.training_frame()
    models = fit_response_models(
        {"y": (frame[["a", "b"]].to_numpy(float), frame["y"].to_numpy(float))},
        random_state=0,
    )
    cands = generate_candidates(spec, ds, models, n=3, seed=0, refine_top_k=3)
    eff = spec.effective_cardinality_groups
    assert len(eff) == 1
    for c in cands:
        assert row_cardinality_ok(spec, c.values, eff)


def test_refined_candidates_respect_min_active_group():
    """min_active=2 over {a,b}: a maximize objective drives both coordinates
    to the origin (the surrogate's extrapolated optimum); the post-check must
    keep the refined picks compliant (fall back to the compliant start)
    instead of deactivating them."""
    from formulab.candidates import generate_candidates
    from formulab.cardinality import row_cardinality_ok
    from formulab.dataset import Dataset, Run
    from formulab.model import fit_response_models
    from formulab.spec import CardinalityGroup, PredictorSpec, ResponseSpec, StudySpec

    spec = StudySpec(
        name="minact",
        predictors=(
            PredictorSpec(name="a", min=0.0, max=10.0),
            PredictorSpec(name="b", min=0.0, max=10.0),
        ),
        responses=(ResponseSpec(name="y", direction="maximize"),),
        cardinality_groups=(
            CardinalityGroup(name="both", members=("a", "b"), min_active=2),
        ),
    )
    rng = np.random.default_rng(11)
    ds = Dataset(spec)
    for i in range(20):
        a = float(rng.uniform(1.0, 9.0))
        b = float(rng.uniform(1.0, 9.0))
        ds.add_run(Run(f"r{i:03d}", {"a": a, "b": b}, {"y": float(-(a + b))}))
    frame = ds.training_frame()
    models = fit_response_models(
        {"y": (frame[["a", "b"]].to_numpy(float), frame["y"].to_numpy(float))},
        random_state=0,
    )
    cands = generate_candidates(spec, ds, models, n=3, seed=0, refine_top_k=3)
    eff = spec.effective_cardinality_groups
    for c in cands:
        assert row_cardinality_ok(spec, c.values, eff)
