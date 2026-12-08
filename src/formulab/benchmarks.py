"""Benchmark harness: evaluate FormuLab on public datasets via simulated lab loops.

Protocol (mirrors the PRD workflow loop on static public data):

1. Initial design: sample ``n_init`` real rows from the dataset (seeded).
2. Each round: fit FormuLab's surrogates on the accumulated data, generate a
   candidate batch (optimal + exploratory), then "measure" every candidate with
   a k-NN oracle over the *full* dataset (the simulated lab: a candidate's true
   response is the mean of its ``oracle_k`` nearest real rows' responses, in
   standardized encoded space).
3. Track per round: training size, best true response found (primary optimize
   response), cumulative best, surrogate CV R², wall time.

The k-NN oracle is assumption-light (no fitted ground truth): it answers "if we
had run this formula, what would the lab have measured?" under the assumption
that the response surface is locally smooth in the encoded predictor space.

``method="random"`` runs the same protocol with uniformly sampled feasible
candidates instead of the optimizer — the baseline for comparison.
"""

from __future__ import annotations

import contextlib
import functools
import io
import json
import shutil
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from formulab import store
from formulab.candidates import generate_candidates, sample_feasible_points
from formulab.cli import main as _cli_main
from formulab.cli import spec_from_dict  # re-exported here for historical imports
from formulab.convergence import convergence_report
from formulab.dataset import Dataset, Run
from formulab.encoding import Encoding
from formulab.model import fit_ensemble_response_models, fit_response_models
from formulab.spec import CategoricalSpec, PredictorSpec, ResponseSpec, StudySpec, spec_to_dict

BENCH_DIR = Path(__file__).resolve().parents[2] / "benchmarks"
SPECS_DIR = BENCH_DIR / "specs"
DATA_DIR = BENCH_DIR / "data" / "normalized"

BENCHMARK_NAMES = (
    "wine_red",
    "wine_white",
    "concrete",
    "energy_efficiency",
    "auto_mpg",
    "stress_d15_m10",
    # MTR family (Spyromitros-Xioufis et al. 2016, via OpenML)
    "andro",
    "atp1d",
    "atp7d",
    "edm",
    "enb",
    "jura",
    "osales",
    "rf1",
    "rf2",
    "scm1d",
    "scm20d",
    "scpf",
    "sf1",
    "sf2",
    "slump",
    "wq",
    # UCI multi-objective sets
    "air_quality",
    "appliances",
)


def load_spec(name: str) -> StudySpec:
    """Load a benchmark study spec by name."""
    if name == "stress_d15_m10":
        return make_stress_study(seed=0)[0]
    return spec_from_dict(json.loads((SPECS_DIR / f"{name}.json").read_text()))


@functools.cache
def load_data(name: str) -> pd.DataFrame:
    """Load a benchmark dataset by name (categorical columns as strings).

    Results are cached: the grid loads each dataset 3x per run, and re-reading
    a 20 MB CSV per run is the dominant memory churn. Callers must treat the
    returned frame as read-only; ``load_data.cache_clear()`` forces a re-read.
    """
    if name == "stress_d15_m10":
        return make_stress_study(seed=0)[1]
    spec = load_spec(name)
    cat_cols = [p.name for p in spec.predictors if not isinstance(p, PredictorSpec)]
    return pd.read_csv(DATA_DIR / f"{name}.csv", dtype={c: str for c in cat_cols})


def rows_to_runs(spec: StudySpec, df: pd.DataFrame, id_prefix: str = "b") -> list[Run]:
    """Convert dataframe rows into validated FormuLab Runs."""
    cat_names = set(spec.categorical_names)
    runs: list[Run] = []
    for i, (_, row) in enumerate(df.iterrows()):
        values: dict[str, float | str] = {}
        for name in spec.predictor_names:
            values[name] = str(row[name]) if name in cat_names else float(row[name])
        responses: dict[str, float | None] = {
            rname: float(row[rname]) for rname in spec.response_names
        }
        runs.append(Run(run_id=f"{id_prefix}{i:05d}", values=values, responses=responses))
    return runs


def _standardize(X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Column-wise range standardization; constant columns get unit range."""
    ranges = np.ptp(X, axis=0) if len(X) else np.ones(X.shape[1])
    ranges = np.where(ranges < 1e-12, 1.0, ranges)
    return (X - X.mean(axis=0)) / ranges, ranges


def knn_oracle(
    spec: StudySpec,
    enc: Encoding,
    df: pd.DataFrame,
    candidate_rows: list[dict[str, float | str]],
    k: int = 5,
) -> dict[str, np.ndarray]:
    """Mean of the ``k`` nearest real rows' responses, per response name.

    Distances are Euclidean in range-standardized encoded space (same space the
    candidate generator uses), so categorical level changes count as movement.
    """
    X_all = enc.encode_frame(df)
    Xs_all, _ = _standardize(X_all)
    y_all = {name: df[name].to_numpy(dtype=float) for name in spec.response_names}

    out: dict[str, np.ndarray] = {}
    if not candidate_rows:
        return {name: np.zeros(0) for name in spec.response_names}

    X_cand, _ = _standardize(enc.encode_batch(candidate_rows))
    for name in spec.response_names:
        y = y_all[name]
        vals = np.zeros(len(candidate_rows))
        for i in range(len(candidate_rows)):
            d = np.linalg.norm(Xs_all - X_cand[i], axis=1)
            # stable argsort keeps ties in dataset order -> deterministic
            idx = np.argsort(d, kind="stable")[:k]
            vals[i] = float(np.mean(y[idx]))
        out[name] = vals
    return out


@dataclass
class RoundStat:
    """One simulated lab round."""

    round: int
    n_train: int
    best_true: float
    cumulative_best: float
    cv_r2: float | None
    wall_s: float
    cumulative_best_all: dict[str, float] = field(default_factory=dict)
    candidates: list[dict[str, float | str]] = field(default_factory=list)


def make_stress_study(
    n: int = 200, d: int = 15, m: int = 10, seed: int = 0
) -> tuple[StudySpec, pd.DataFrame]:
    """Synthetic NFR-2 stress study: d box predictors, m smooth noisy responses.

    Responses are random Fourier-feature surfaces plus Gaussian noise — learnable
    but non-trivial, sized to the PRD's target regime (n≈200, d=15, m=10) for
    wall-time measurement. Clearly synthetic: not real lab data.
    """
    rng = np.random.default_rng(seed)
    X = rng.uniform(0.0, 1.0, size=(n, d))
    predictors = tuple(PredictorSpec(name=f"x{i:02d}", min=0.0, max=1.0) for i in range(d))
    responses = tuple(ResponseSpec(name=f"y{j:02d}", direction="maximize") for j in range(m))

    Y = np.zeros((n, m))
    for j in range(m):
        a = rng.normal(size=d)
        w = rng.uniform(0.5, 4.0, size=d)
        p = rng.uniform(0.0, 2.0 * np.pi, size=d)
        Y[:, j] = np.sin(X * w + p) @ a + 0.1 * (X @ rng.normal(size=d))
        Y[:, j] += rng.normal(0.0, 0.1, size=n)

    df = pd.DataFrame(X, columns=[p.name for p in predictors])
    for j, r in enumerate(responses):
        df[r.name] = Y[:, j]
    spec = StudySpec(name="stress_d15_m10", predictors=predictors, responses=responses)
    return spec, df


def simulate(
    spec: StudySpec,
    df: pd.DataFrame,
    *,
    n_init: int = 28,
    rounds: int = 5,
    n_optimal: int = 3,
    n_explore: int = 1,
    seed: int = 0,
    oracle_k: int = 5,
    method: str = "formulab",
    model: str = "gp",
    pool_method: str = "uniform",
    refine_top_k: int = 0,
    warm_start: bool = False,
) -> list[RoundStat]:
    """Run the simulated lab loop; return per-round statistics.

    ``method="formulab"`` uses the optimizer; ``method="random"`` samples
    uniformly feasible candidates under the identical protocol.
    ``model="gp"`` fits one Matern-5/2 GP per response; ``model="ensemble"``
    fits a kernel-family ensemble (M3); ``model="ensemble+rf"`` adds a
    random-forest second opinion.
    Phase 4.5 knobs: ``pool_method`` ("uniform"|"sobol") selects the candidate
    pool sampler; ``refine_top_k`` L-BFGS-B polishes the top-scoring optimal
    candidates; ``warm_start`` seeds each round's GP kernel theta from the
    previous round's fitted hyperparameters.
    """
    if method not in ("formulab", "random"):
        raise ValueError(f"unknown method {method!r}")
    if model not in ("gp", "ensemble", "ensemble+rf"):
        raise ValueError(f"unknown model {model!r} (expected gp, ensemble, or ensemble+rf)")
    if pool_method not in ("uniform", "sobol"):
        raise ValueError(f"unknown pool_method {pool_method!r} (expected uniform or sobol)")

    rng = np.random.default_rng(seed)
    ds = Dataset(spec)
    enc = Encoding(spec)
    models: dict = {}

    # Initial design: real rows from the dataset (same seed -> same rows for both methods).
    n_init = min(n_init, len(df))
    idx = np.sort(rng.choice(len(df), size=n_init, replace=False))
    for i in idx:
        ds.add_run(rows_to_runs(spec, df.iloc[[i]], id_prefix=f"init{i}")[0])

    primary = next(r.name for r in spec.responses if r.role == "optimize")
    direction = spec.response(primary).direction
    maximize = direction == "maximize"

    cumulative: float | None = None
    cumulative_all: dict[str, float] = {}
    opt_dirs = {r.name: r.direction for r in spec.responses if r.role == "optimize"}
    stats: list[RoundStat] = []
    theta_prev: dict[str, np.ndarray] | None = None  # warm-start carry-over

    for rnd in range(rounds):
        t0 = time.perf_counter()
        if method == "formulab":
            train = ds.training_frame()
            data: dict[str, tuple[np.ndarray, np.ndarray]] = {}
            for rname in spec.response_names:
                y = train[rname]
                keep = y.notna()
                rows = train.loc[keep, spec.predictor_names].to_dict("records")
                X = enc.encode_batch(rows)
                if len(X):
                    data[rname] = (X, y[keep].to_numpy(dtype=float))
            theta0 = theta_prev if warm_start else None
            if model == "gp":
                models = fit_response_models(
                    data, random_state=seed + rnd, n_jobs=-1, theta0=theta0
                )
            elif model == "ensemble":
                models = fit_ensemble_response_models(data, random_state=seed + rnd, n_jobs=-1)
            else:  # ensemble+rf
                models = fit_ensemble_response_models(
                    data, random_state=seed + rnd, include_rf=True, n_jobs=-1
                )
            if warm_start and model == "gp":
                theta_prev = {name: m.theta for name, m in models.items()}
            cands = generate_candidates(
                spec,
                ds,
                models,
                n=n_optimal,
                n_explore=n_explore,
                seed=seed + rnd,
                encoding=enc,
                pool_method=pool_method,
                refine_top_k=refine_top_k,
            )
            cand_rows = [c.values for c in cands]
        else:
            cand_rows = sample_feasible_points(spec, n_optimal + n_explore, seed=seed + rnd)

        oracle = knn_oracle(spec, enc, df, cand_rows, k=oracle_k)
        for i, row in enumerate(cand_rows):
            responses = {name: float(oracle[name][i]) for name in spec.response_names}
            ds.add_run(Run(run_id=f"r{rnd}_{i}", values=dict(row), responses=responses))

        # Track the primary response trajectory (scalar, backward compatible)
        # plus per-target cumulative bests, each in its own direction.
        if cand_rows:
            primary_oracle = np.array([oracle[primary][i] for i in range(len(cand_rows))])
            best_round = (
                float(np.max(primary_oracle)) if maximize else float(np.min(primary_oracle))
            )
        else:
            best_round = float("nan")
        frame = ds.to_frame()
        init_best = frame[primary]
        first_best = float(np.max(init_best)) if maximize else float(np.min(init_best))
        cumulative = first_best if cumulative is None else cumulative
        cumulative = max(cumulative, best_round) if maximize else min(cumulative, best_round)
        for rname, dirn in opt_dirs.items():
            maximize_t = dirn == "maximize"
            if rname not in cumulative_all:
                col = frame[rname]
                cumulative_all[rname] = float(np.max(col)) if maximize_t else float(np.min(col))
            if cand_rows:
                arr = np.array([oracle[rname][i] for i in range(len(cand_rows))])
                best_t = float(np.max(arr)) if maximize_t else float(np.min(arr))
                cumulative_all[rname] = (
                    max(cumulative_all[rname], best_t)
                    if maximize_t
                    else min(cumulative_all[rname], best_t)
                )

        cv_r2: float | None = None
        if method == "formulab":
            r2s = []
            for r in spec.responses:
                if r.role != "optimize":
                    continue
                m = models[r.name].cv_report()
                if not np.isnan(m["r2"]):
                    r2s.append(m["r2"])
            cv_r2 = float(np.mean(r2s)) if r2s else None

        wall = time.perf_counter() - t0
        stats.append(
            RoundStat(
                round=rnd,
                n_train=len(ds.runs),
                best_true=best_round,
                cumulative_best=cumulative,
                cumulative_best_all=dict(cumulative_all),
                cv_r2=cv_r2,
                wall_s=wall,
                candidates=[dict(r) for r in cand_rows],
            )
        )
    return stats


@dataclass
class StudyLoopResult:
    """Aggregate outcome of :func:`study_loop` (Phase 4 acceptance)."""

    study: str
    n_iterations: int
    trajectory: list[dict]  # best_observed dict per logged iteration
    stable: bool
    stable_for: int
    final_best: float  # best observed value of the primary optimize response
    wall_s: float


def _cli(argv: list[str]) -> None:
    """Run the real CLI in-process with output suppressed; raise on failure."""
    out, err = io.StringIO(), io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
        rc = _cli_main(argv)
    if rc != 0:
        raise RuntimeError(
            f"formulab {' '.join(argv)} failed: {(err.getvalue() or out.getvalue()).strip()}"
        )


def study_loop(
    spec: StudySpec,
    df: pd.DataFrame,
    study_name: str,
    *,
    seed: int = 0,
    model: str = "gp",
    n_init: int = 28,
    rounds: int = 5,
    n_optimal: int = 3,
    n_explore: int = 1,
    oracle_k: int = 5,
    patience: int = 3,
) -> StudyLoopResult:
    """Drive the persisted study loop through the real CLI (in-process).

    This is the Phase 4 acceptance path: the harness plays the lab against the
    same persistence surface a user would touch — ``study create`` →
    ``results ingest`` (initial design) → ``optimize --study`` +
    ``results ingest`` (oracle-measured candidate batch) per round.

    Candidate responses are measured with the k-NN oracle over the full
    dataset (same protocol as :func:`simulate`).  ``FORMULAB_HOME`` is read
    from the environment at call time; an existing study with the same name
    is wiped first so reruns are clean.
    """
    if model not in ("gp", "ensemble", "ensemble+rf"):
        raise ValueError(f"unknown model {model!r} (expected gp, ensemble, or ensemble+rf)")

    t0 = time.perf_counter()
    shutil.rmtree(store.study_dir(study_name), ignore_errors=True)  # validates name

    home = store.studies_root().parent
    specs_dir = home / "_specs"
    specs_dir.mkdir(parents=True, exist_ok=True)
    work = specs_dir / study_name
    work.mkdir(parents=True, exist_ok=True)

    spec_file = specs_dir / f"{study_name}.json"
    spec_file.write_text(json.dumps(spec_to_dict(spec)))
    _cli(["study", "create", study_name, "--spec", str(spec_file)])

    # Initial design: seeded sample of real rows (same protocol as simulate).
    rng = np.random.default_rng(seed)
    n = min(n_init, len(df))
    idx = np.sort(rng.choice(len(df), size=n, replace=False))
    init = df.iloc[idx].copy()
    init.insert(0, "run_id", [f"init{i:05d}" for i in range(n)])
    init_csv = work / "initial.csv"
    init.to_csv(init_csv, index=False)
    _cli(["results", "ingest", study_name, "--file", str(init_csv)])

    enc = Encoding(spec)
    for rnd in range(rounds):
        cands_csv = work / f"cands_r{rnd}.csv"
        _cli(
            [
                "optimize",
                "--study",
                study_name,
                "--n",
                str(n_optimal),
                "--n-explore",
                str(n_explore),
                "--seed",
                str(seed + rnd),
                "--model",
                model,
                "--out",
                str(cands_csv),
            ]
        )
        # Categorical levels that look numeric (e.g. energy 'orientation'
        # levels '2'..'5') must not be re-inferred as int by pandas.
        cat_dtypes = {p.name: str for p in spec.predictors if isinstance(p, CategoricalSpec)}
        cand_df = pd.read_csv(cands_csv, dtype=cat_dtypes)
        cand_rows = cand_df[list(spec.predictor_names)].to_dict("records")
        oracle = knn_oracle(spec, enc, df, cand_rows, k=oracle_k)
        res = pd.DataFrame({"run_id": cand_df["run_id"].astype(str).tolist()})
        for rname in spec.response_names:
            res[rname] = oracle[rname]
        res_csv = work / f"results_r{rnd}.csv"
        res.to_csv(res_csv, index=False)
        _cli(["results", "ingest", study_name, "--file", str(res_csv)])

    recs = store.iterations(study_name)
    rep = convergence_report(recs, patience=patience)
    primary = next(r.name for r in spec.responses if r.role == "optimize")
    trajectory = [r.get("best_observed", {}) for r in recs]
    final_best = float(trajectory[-1].get(primary, float("nan"))) if trajectory else float("nan")
    return StudyLoopResult(
        study=study_name,
        n_iterations=rep.n_iterations,
        trajectory=trajectory,
        stable=rep.stable,
        stable_for=rep.stable_for,
        final_best=final_best,
        wall_s=time.perf_counter() - t0,
    )
