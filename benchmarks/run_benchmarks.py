"""Run the benchmark suite and write performance stats.

Usage:
    python benchmarks/run_benchmarks.py            # all datasets, 3 seeds
    python benchmarks/run_benchmarks.py --seeds 5  # more seeds

For each dataset x method (formulab, random) x seed, runs the simulated lab
loop (see formulab.benchmarks.simulate) and aggregates:

- final cumulative best (primary optimize response)
- rounds to reach 90% / 95% of the dataset's global best response
- mean wall time per round (NFR-2 check)
- final surrogate CV R² (formulab only)

Writes benchmarks/results/results.csv (machine-readable) and prints a summary
table. Rerun fetch.py first if specs/data changed.
"""

from __future__ import annotations

import argparse
import os
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.exceptions import ConvergenceWarning

from formulab import benchmarks as bench

# sklearn GP fits on high-dimensional sets (e.g. scm1d: 280 predictors) emit
# thousands of ConvergenceWarnings per run; unfiltered they drown the run log
# (217 MB observed on the 2026-12-08 MTR grid). They carry no signal for
# benchmarking. The fits run in joblib/loky workers (n_jobs=-1), which are
# fresh interpreters with default filters — PYTHONWARNINGS is the only
# mechanism that reaches them, and the -W parser rejects dotted category
# names ("invalid module name"), so workers ignore everything while the
# parent filters precisely by category.
os.environ.setdefault("PYTHONWARNINGS", "ignore")
warnings.filterwarnings("ignore", category=ConvergenceWarning)

HERE = Path(__file__).resolve().parent
RESULTS = HERE / "results"

# Protocol matching the PRD workflow: ~28 initial runs, converge by ~48 total.
PROTOCOL = {"n_init": 28, "rounds": 5, "n_optimal": 3, "n_explore": 1}


def global_best(name: str) -> tuple[float, float]:
    """(best, range) of the primary optimize response across the full dataset.

    best is the dataset optimum in the response's direction; range is max-min of
    the response column, used for scale-free convergence thresholds.
    """
    spec = bench.load_spec(name)
    df = bench.load_data(name)
    primary = next(r.name for r in spec.responses if r.role == "optimize")
    direction = spec.response(primary).direction
    col = df[primary]
    best = float(col.max() if direction == "maximize" else col.min())
    return best, float(col.max() - col.min())


def per_target_gbest(name: str) -> dict[str, float]:
    """Dataset optimum (in each response's own direction) per optimize response.

    Used for the multi-objective "full picture" metric: the mean of per-target
    final gap % across ALL optimize responses, not just the primary one.
    """
    spec = bench.load_spec(name)
    df = bench.load_data(name)
    out: dict[str, float] = {}
    for r in spec.responses:
        if r.role != "optimize":
            continue
        col = df[r.name]
        out[r.name] = float(col.max() if r.direction == "maximize" else col.min())
    return out


def run_one(
    name: str,
    method: str,
    seed: int,
    model: str = "gp",
    pool_method: str = "uniform",
    refine_top_k: int = 0,
    warm_start: bool = False,
) -> dict:
    spec = bench.load_spec(name)
    df = bench.load_data(name)
    t0 = time.perf_counter()
    stats = bench.simulate(
        spec,
        df,
        seed=seed,
        method=method,
        model=model if method == "formulab" else "gp",
        pool_method=pool_method,
        refine_top_k=refine_top_k,
        warm_start=warm_start,
        **PROTOCOL,
    )
    total_s = time.perf_counter() - t0

    gbest, grange = global_best(name)
    primary = next(r.name for r in spec.responses if r.role == "optimize")
    direction = spec.response(primary).direction
    maximize = direction == "maximize"

    # Convergence thresholds, direction-aware: "90% of the way" means the
    # cumulative best is within 10% of the dataset's response range from gbest.
    def reached(frac: float) -> int | None:
        tol = (1.0 - frac) * grange
        for s in stats:
            ok = s.cumulative_best >= gbest - tol if maximize else s.cumulative_best <= gbest + tol
            if ok:
                return s.round + 1
        return None

    final = stats[-1]
    cv = [s.cv_r2 for s in stats if s.cv_r2 is not None]
    # Multi-objective "full picture": mean of per-target final gap % across all
    # optimize responses (equals final_gap_pct for single-target datasets).
    tgbest = per_target_gbest(name)
    gaps_all = []
    for rname, gbest_t in tgbest.items():
        final_t = final.cumulative_best_all.get(rname, float("nan"))
        if not np.isnan(final_t):
            gaps_all.append(abs(final_t - gbest_t) / abs(gbest_t) * 100 if gbest_t else 0.0)
    return {
        "dataset": name,
        "method": method,
        "model": model if method == "formulab" else "-",
        "pool_method": pool_method if method == "formulab" else "-",
        "refine_top_k": refine_top_k if method == "formulab" else "-",
        "warm_start": warm_start if method == "formulab" else "-",
        "seed": seed,
        "n_predictors": len(spec.predictors),
        "n_responses": len(spec.response_names),
        "global_best": gbest,
        "final_best": final.cumulative_best,
        "final_gap_pct": abs(final.cumulative_best - gbest) / abs(gbest) * 100 if gbest else 0.0,
        "mean_gap_pct_all": float(np.mean(gaps_all)) if gaps_all else 0.0,
        "rounds_to_90pct": reached(0.90),
        "rounds_to_95pct": reached(0.95),
        "mean_round_s": float(np.mean([s.wall_s for s in stats])),
        "max_round_s": float(np.max([s.wall_s for s in stats])),
        "total_s": total_s,
        "final_cv_r2": float(np.mean(cv)) if cv else float("nan"),
        "trajectory": [round(s.cumulative_best, 4) for s in stats],
    }


def run_one_loop(name: str, seed: int, model: str = "gp") -> dict:
    """Phase 4 acceptance row: drive the persisted study loop via the real CLI."""
    spec = bench.load_spec(name)
    df = bench.load_data(name)
    res = bench.study_loop(spec, df, study_name=name, seed=seed, model=model, **PROTOCOL)

    gbest, grange = global_best(name)
    primary = next(r.name for r in spec.responses if r.role == "optimize")
    maximize = spec.response(primary).direction == "maximize"
    traj = [tb.get(primary, float("nan")) for tb in res.trajectory]

    def reached(frac: float) -> int | None:
        tol = (1.0 - frac) * grange
        for i, v in enumerate(traj):
            ok = v >= gbest - tol if maximize else v <= gbest + tol
            if ok:
                return i + 1
        return None

    final_best = traj[-1] if traj else float("nan")
    mean_round = res.wall_s / max(1, res.n_iterations)
    return {
        "dataset": name,
        "method": "study_loop",
        "model": model,
        "seed": seed,
        "n_predictors": len(spec.predictors),
        "n_responses": len(spec.response_names),
        "global_best": gbest,
        "final_best": final_best,
        "final_gap_pct": abs(final_best - gbest) / abs(gbest) * 100 if gbest else 0.0,
        "rounds_to_90pct": reached(0.90),
        "rounds_to_95pct": reached(0.95),
        "mean_round_s": mean_round,
        "max_round_s": mean_round,
        "total_s": res.wall_s,
        "final_cv_r2": float("nan"),
        "stable": res.stable,
        "stable_for": res.stable_for,
        "trajectory": [round(v, 4) for v in traj],
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--seeds", type=int, default=3, help="seeds per dataset x method x model")
    ap.add_argument("--datasets", nargs="*", default=list(bench.BENCHMARK_NAMES))
    ap.add_argument(
        "--models",
        nargs="+",
        default=["gp"],
        choices=["gp", "ensemble", "ensemble+rf"],
        help="surrogate model(s) to benchmark (formulab method only)",
    )
    ap.add_argument("--suffix", default="", help="output filename suffix, e.g. _m3")
    ap.add_argument(
        "--loop",
        action="store_true",
        help="Phase 4 acceptance: drive the persisted study loop "
        "(study create/ingest/optimize) instead of simulate()",
    )
    ap.add_argument(
        "--pool-method",
        choices=("uniform", "sobol"),
        default="uniform",
        help="Phase 4.5: candidate pool sampler for the simulate() path",
    )
    ap.add_argument(
        "--refine-top-k",
        type=int,
        default=0,
        help="Phase 4.5: L-BFGS-B polish the top-k optimal candidates",
    )
    ap.add_argument(
        "--warm-start",
        action="store_true",
        help="Phase 4.5: seed each round's GP theta from the previous round",
    )
    ap.add_argument(
        "--phase45",
        action="store_true",
        help="Phase 4.5 acceptance batch: baseline vs sobol vs sobol+refine "
        "vs sobol+refine+warm-start on every dataset x seed",
    )
    args = ap.parse_args()

    RESULTS.mkdir(parents=True, exist_ok=True)
    if args.phase45:
        # Phase 4.5 acceptance: four configurations x datasets x seeds. The
        # baseline row doubles as the regression check against results_p4.csv.
        configs = [
            {"pool_method": "uniform", "refine_top_k": 0, "warm_start": False},
            {"pool_method": "sobol", "refine_top_k": 0, "warm_start": False},
            {"pool_method": "sobol", "refine_top_k": 3, "warm_start": False},
            {"pool_method": "sobol", "refine_top_k": 3, "warm_start": True},
        ]
        # Crash-resilience: append each dataset's rows as they complete and
        # skip datasets already complete on disk (OOM kill loses only the
        # dataset in flight, not the whole grid).
        expected = len(configs) * args.seeds
        completed = _completed_datasets(args.suffix, expected)
        if completed:
            print(f"resume: skipping {len(completed)} complete dataset(s): {sorted(completed)}", flush=True)
        failures: list[tuple[str, str]] = []
        for name in args.datasets:
            if name in completed:
                continue
            try:
                ds_rows: list[dict] = []
                for cfg in configs:
                    for seed in range(args.seeds):
                        row = run_one(name, "formulab", seed, model="gp", **cfg)
                        ds_rows.append(row)
                        print(
                            f"{name:18s} pool={cfg['pool_method']:7s} "
                            f"refine={cfg['refine_top_k']} warm={cfg['warm_start']!s:5s} seed={seed}  "
                            f"final={row['final_best']:.4g} (gap {row['final_gap_pct']:.2f}%)  "
                            f"round={row['mean_round_s']:.2f}s"
                        )
                _append_results(ds_rows, args.suffix)
            except Exception as exc:  # noqa: BLE001 - benchmark harness: one bad
                failures.append((name, repr(exc)))  # dataset must not kill grid
                print(f"{name:18s} FAILED: {exc!r}", flush=True)
        # Summarize what is actually on disk: the per-dataset appends are
        # the source of truth; the startup `rows` snapshot would clobber them.
        _write_and_summarize(_read_results(args.suffix), args.suffix)
        if failures:
            print(f"\n{len(failures)} dataset(s) FAILED: {[n for n, _ in failures]}")
        return

    if args.loop:
        # Keep benchmark studies out of the user's real store.
        os.environ["FORMULAB_HOME"] = str(HERE / ".formulab_home")
    rows = []
    for name in args.datasets:
        if args.loop:
            for model in args.models:
                for seed in range(args.seeds):
                    row = run_one_loop(name, seed, model)
                    rows.append(row)
                    print(
                        f"{name:18s} study_loop model={model:12s} seed={seed}  "
                        f"final={row['final_best']:.4g} (gap {row['final_gap_pct']:.2f}%)  "
                        f"r90={row['rounds_to_90pct']} r95={row['rounds_to_95pct']}  "
                        f"round={row['mean_round_s']:.2f}s  stable={row['stable']}"
                    )
            continue
        for method in ("formulab", "random"):
            models = args.models if method == "formulab" else ["-"]
            for model in models:
                for seed in range(args.seeds):
                    row = run_one(name, method, seed, model)
                    rows.append(row)
                    print(
                        f"{name:18s} {method:9s} model={model:12s} seed={seed}  "
                        f"final={row['final_best']:.4g} (gap {row['final_gap_pct']:.2f}%)  "
                        f"r90={row['rounds_to_90pct']} r95={row['rounds_to_95pct']}  "
                        f"round={row['mean_round_s']:.2f}s  cvR2={row['final_cv_r2']:.3f}"
                    )

    _write_and_summarize(rows, args.suffix)


def _append_results(rows: list[dict], suffix: str) -> None:
    """Durability: append one finished dataset's rows to results{suffix}.csv.

    The 4 GB box OOM-killed the first full-MTR grid at 192/288 runs with
    every result held in memory; appending per dataset bounds the loss to
    the dataset in flight.
    """
    if not rows:
        return
    out = RESULTS / f"results{suffix}.csv"
    pd.DataFrame(rows).to_csv(out, mode="a", header=not out.exists(), index=False)


def _read_results(suffix: str) -> list[dict]:
    out = RESULTS / f"results{suffix}.csv"
    if not out.exists() or out.stat().st_size == 0:
        return []
    return pd.read_csv(out).to_dict("records")


def _completed_datasets(suffix: str, expected: int) -> set[str]:
    """Datasets whose on-disk row count is >= expected (resume support).

    Resume assumes a fixed protocol per suffix (same configs x seeds);
    use a new suffix to change the protocol.
    """
    out = RESULTS / f"results{suffix}.csv"
    if not out.exists() or out.stat().st_size == 0:
        return set()
    counts = pd.read_csv(out).groupby("dataset").size()
    return {str(name) for name, n in counts.items() if int(n) >= expected}


def _write_and_summarize(rows: list[dict], suffix: str) -> None:
    # Raw per-run results first, then the aggregate summary.
    out = RESULTS / f"results{suffix}.csv"
    pd.DataFrame(rows).to_csv(out, index=False)
    print(f"\nwrote {out} ({len(rows)} runs)")

    # Aggregate summary: dataset x method x model x Phase 4.5 knobs
    df = pd.DataFrame(rows)
    group_cols = ["dataset", "method", "model"]
    if "pool_method" in df.columns and (df["pool_method"] != "-").any():
        group_cols += ["pool_method", "refine_top_k", "warm_start"]
    agg = (
        df.groupby(group_cols)
        .agg(
            final_best=("final_best", "mean"),
            gap_pct=("final_gap_pct", "mean"),
            gap_all_pct=("mean_gap_pct_all", "mean"),
            r90=("rounds_to_90pct", lambda s: s.mean(skipna=True)),
            r95=("rounds_to_95pct", lambda s: s.mean(skipna=True)),
            round_s=("mean_round_s", "mean"),
            cv_r2=("final_cv_r2", "mean"),
        )
        .reset_index()
    )
    print("\n=== summary (mean over seeds) ===")
    print(agg.to_string(index=False))
    agg.to_csv(RESULTS / f"summary{suffix}.csv", index=False)


if __name__ == "__main__":
    main()
