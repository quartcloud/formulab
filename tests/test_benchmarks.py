"""Benchmark harness contracts: specs validate, oracle is correct, simulation is deterministic."""

from __future__ import annotations

import itertools

import numpy as np
import pytest

from formulab import benchmarks as bench
from formulab.dataset import Dataset
from formulab.spec import CategoricalSpec


def test_all_public_specs_load_and_validate():
    """Every public benchmark spec loads and every dataset row validates against it."""
    names = [n for n in bench.BENCHMARK_NAMES if n != "stress_d15_m10"]
    assert set(names) == {
        "wine_red", "wine_white", "concrete", "energy_efficiency", "auto_mpg",
        "andro", "atp1d", "atp7d", "edm", "enb", "jura", "osales",
        "rf1", "rf2", "scm1d", "scm20d", "scpf", "sf1", "sf2",
        "slump", "wq", "air_quality", "appliances",
    }
    for name in names:
        spec = bench.load_spec(name)
        df = bench.load_data(name)
        ds = Dataset(spec)
        runs = bench.rows_to_runs(spec, df)
        assert len(runs) == len(df)
        for run in runs:
            ds.add_run(run)  # raises ValueError on any validation failure


def test_load_data_is_cached_between_calls():
    """The grid loads each dataset 3x per run; load_data must not re-read/reallocate."""
    df1 = bench.load_data("edm")
    df2 = bench.load_data("edm")
    assert df1 is df2


def test_load_data_cache_can_be_cleared():
    """Callers needing a fresh frame can clear the cache; content is unchanged."""
    df1 = bench.load_data("edm")
    bench.load_data.cache_clear()
    df2 = bench.load_data("edm")
    assert df1 is not df2
    assert df1.equals(df2)


def test_stress_study_has_target_shape():
    """The synthetic NFR-2 stress study has d=15 predictors, m=10 responses, n rows."""
    spec, df = bench.make_stress_study(n=200, d=15, m=10, seed=0)
    assert len(spec.predictors) == 15
    assert len(spec.responses) == 10
    assert len(df) == 200
    ds = Dataset(spec)
    for run in bench.rows_to_runs(spec, df):
        ds.add_run(run)


def test_knn_oracle_matches_manual_mean():
    """Oracle returns the mean of the k nearest real rows' responses (encoded space)."""
    from formulab.spec import PredictorSpec, ResponseSpec, StudySpec

    spec = StudySpec(
        name="tiny",
        predictors=(PredictorSpec(name="x", min=0.0, max=1.0),),
        responses=(ResponseSpec(name="y", direction="maximize"),),
    )
    # 5 rows on a line; query at x=0.5 with k=3 -> neighbors at 0.4, 0.5, 0.6
    df_rows = [{"x": 0.0, "y": 1.0}, {"x": 0.2, "y": 2.0}, {"x": 0.4, "y": 3.0},
               {"x": 0.5, "y": 4.0}, {"x": 0.6, "y": 5.0}, {"x": 1.0, "y": 6.0}]
    import pandas as pd

    df = pd.DataFrame(df_rows)
    enc = bench.Encoding(spec)
    out = bench.knn_oracle(spec, enc, df, [{"x": 0.5}], k=3)
    # nearest three x values to 0.5: 0.4, 0.5, 0.6 -> y means (3+4+5)/3 = 4.0
    assert out["y"][0] == pytest.approx(4.0)


def test_simulation_is_deterministic_under_seed():
    """Same seed + same data -> identical best-found trajectory (NFR-1)."""
    spec = bench.load_spec("concrete")
    df = bench.load_data("concrete")
    a = bench.simulate(spec, df, n_init=20, rounds=2, n_optimal=2, n_explore=1, seed=7)
    b = bench.simulate(spec, df, n_init=20, rounds=2, n_optimal=2, n_explore=1, seed=7)
    assert [r.cumulative_best for r in a] == [r.cumulative_best for r in b]
    assert [r.n_train for r in a] == [r.n_train for r in b]


def test_simulation_grows_dataset_and_tracks_best():
    """Each round adds batch-size runs; cumulative best moves monotonically toward the optimum."""
    spec = bench.load_spec("energy_efficiency")  # two minimize responses
    df = bench.load_data("energy_efficiency")
    stats = bench.simulate(spec, df, n_init=20, rounds=3, n_optimal=2, n_explore=1, seed=0)
    # each round adds n_optimal + n_explore = 3 runs; n_train is the size after that round
    assert [s.n_train for s in stats] == [23, 26, 29]
    # primary response is heating_load (minimize): cumulative best must be non-increasing
    bests = [s.cumulative_best for s in stats]
    assert all(b1 <= b0 + 1e-9 for b0, b1 in itertools.pairwise(bests))
    # and it should improve on the initial-design best at least once over 3 rounds
    assert bests[-1] <= min(s.best_true for s in stats) + 1e-9


def test_random_baseline_candidates_are_feasible():
    """Random-search baseline stays within predictor bounds / categorical levels."""
    spec = bench.load_spec("auto_mpg")
    df = bench.load_data("auto_mpg")
    stats = bench.simulate(spec, df, n_init=20, rounds=2, n_optimal=2, n_explore=1,
                           seed=0, method="random")
    levels = {p.name: set(p.levels) for p in spec.predictors if isinstance(p, CategoricalSpec)}
    for s in stats:
        for cand in s.candidates:
            for p in spec.predictors:
                v = cand[p.name]
                if isinstance(p, CategoricalSpec):
                    assert str(v) in levels[p.name]
                else:
                    assert p.min <= float(v) <= p.max


def test_simulate_model_ensemble_is_deterministic_under_seed():
    """M3: model='ensemble' runs end-to-end and is seed-deterministic (NFR-1)."""
    spec = bench.load_spec("concrete")
    df = bench.load_data("concrete")
    kwargs = {"n_init": 20, "rounds": 2, "n_optimal": 2, "n_explore": 1, "seed": 7}
    a = bench.simulate(spec, df, model="ensemble", **kwargs)
    b = bench.simulate(spec, df, model="ensemble", **kwargs)
    assert [r.cumulative_best for r in a] == [r.cumulative_best for r in b]
    assert [r.n_train for r in a] == [r.n_train for r in b]
    # cv_r2 is reported per round for ensemble mode too (mean of member CV R^2)
    assert all(np.isfinite(r.cv_r2) for r in a)


def test_simulate_model_ensemble_rf_runs():
    """M3: model='ensemble+rf' (ensemble + RF second opinion) runs end-to-end."""
    spec = bench.load_spec("concrete")
    df = bench.load_data("concrete")
    stats = bench.simulate(spec, df, n_init=20, rounds=1, n_optimal=2, n_explore=1,
                           seed=0, model="ensemble+rf")
    assert len(stats) == 1
    assert stats[0].n_train == 23


def test_simulate_unknown_model_raises():
    spec = bench.load_spec("concrete")
    df = bench.load_data("concrete")
    with pytest.raises(ValueError):
        bench.simulate(spec, df, n_init=10, rounds=1, seed=0, model="bogus")
