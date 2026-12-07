"""Tests for formulab.convergence — iteration-history signals (FR-11, G8).

The convergence module aggregates a study's iteration records (plain dicts as
stored in iterations.jsonl) into a report: current best observed, predicted
improvement room, prediction-interval width, and a stability flag that fires
when the best-observed vector is unchanged for `patience` consecutive
iterations.  Direction-aware numbers (best observed, improvement) are computed
by the caller (the CLI, which knows the spec); this module only aggregates.
"""

from formulab.convergence import convergence_report


def _rec(i, best_obs, pred_imp=None, width=None):
    return {
        "iteration": i,
        "best_observed": best_obs,
        "predicted_improvement": pred_imp or {},
        "interval_width": width or {},
    }


def test_empty_history():
    rep = convergence_report([])
    assert rep.n_iterations == 0
    assert rep.stable is False
    assert rep.stable_for == 0
    assert rep.best_observed == {}
    assert rep.trajectory == []


def test_state_comes_from_last_record():
    recs = [
        _rec(1, {"y": 1.0}, pred_imp={"y": 0.5}, width={"y": 0.2}),
        _rec(2, {"y": 2.0}, pred_imp={"y": 0.1}, width={"y": 0.4}),
    ]
    rep = convergence_report(recs)
    assert rep.n_iterations == 2
    assert rep.best_observed == {"y": 2.0}
    assert rep.predicted_improvement == {"y": 0.1}
    assert rep.interval_width == {"y": 0.4}


def test_stable_after_patience_consecutive_unchanged():
    recs = [_rec(i, {"y": 5.0}) for i in range(1, 5)]  # 4 identical vectors
    rep = convergence_report(recs, patience=3)
    assert rep.stable is True
    assert rep.stable_for == 3


def test_not_stable_while_improving():
    recs = [_rec(i, {"y": float(i)}) for i in range(1, 6)]
    rep = convergence_report(recs, patience=3)
    assert rep.stable is False
    assert rep.stable_for == 0


def test_stability_streak_resets_on_improvement():
    # vectors: 1, 1, 2, 2, 2 -> unchanged transitions: d=[1,0,1,1], trailing run 2
    recs = [_rec(i, {"y": v}) for i, v in enumerate([1.0, 1.0, 2.0, 2.0, 2.0], 1)]
    rep = convergence_report(recs, patience=3)
    assert rep.stable is False
    assert rep.stable_for == 2
    # one more identical record completes the streak
    recs2 = recs + [_rec(6, {"y": 2.0})]
    rep2 = convergence_report(recs2, patience=3)
    assert rep2.stable is True
    assert rep2.stable_for == 3


def test_single_record_is_never_stable():
    rep = convergence_report([_rec(1, {"y": 1.0})], patience=3)
    assert rep.stable is False
    assert rep.stable_for == 0


def test_stability_uses_full_best_observed_vector():
    # y unchanged but z improving -> not stable
    recs = [
        _rec(1, {"y": 1.0, "z": 1.0}),
        _rec(2, {"y": 1.0, "z": 2.0}),
        _rec(3, {"y": 1.0, "z": 3.0}),
        _rec(4, {"y": 1.0, "z": 4.0}),
    ]
    rep = convergence_report(recs, patience=3)
    assert rep.stable is False


def test_trajectory_exposed_per_iteration():
    recs = [_rec(i, {"y": float(i)}) for i in range(1, 4)]
    rep = convergence_report(recs)
    assert len(rep.trajectory) == 3
    assert [t["y"] for t in rep.trajectory] == [1.0, 2.0, 3.0]