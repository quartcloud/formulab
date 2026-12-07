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
from pathlib import Path

import numpy as np
import pandas as pd

from formulab import benchmarks as bench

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


def run_one(name: str, method: str, seed: int, model: str = "gp") -> dict:
    spec = bench.load_spec(name)
    df = bench.load_data(name)
    t0 = time.perf_counter()
    stats = bench.simulate(
        spec, df, seed=seed, method=method,
        model=model if method == "formulab" else "gp", **PROTOCOL,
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
    return {
        "dataset": name,
        "method": method,
        "model": model if method == "formulab" else "-",
        "seed": seed,
        "n_predictors": len(spec.predictors),
        "n_responses": len(spec.response_names),
        "global_best": gbest,
        "final_best": final.cumulative_best,
        "final_gap_pct": abs(final.cumulative_best - gbest) / abs(gbest) * 100 if gbest else 0.0,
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
    ap.add_argument("--models", nargs="+", default=["gp"],
                    choices=["gp", "ensemble", "ensemble+rf"],
                    help="surrogate model(s) to benchmark (formulab method only)")
    ap.add_argument("--suffix", default="", help="output filename suffix, e.g. _m3")
    ap.add_argument("--loop", action="store_true",
                    help="Phase 4 acceptance: drive the persisted study loop "
                         "(study create/ingest/optimize) instead of simulate()")
    args = ap.parse_args()

    RESULTS.mkdir(parents=True, exist_ok=True)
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

    out = RESULTS / f"results{args.suffix}.csv"
    pd.DataFrame(rows).to_csv(out, index=False)
    print(f"\nwrote {out} ({len(rows)} runs)")

    # Aggregate summary: dataset x method x model
    df = pd.DataFrame(rows)
    agg = (
        df.groupby(["dataset", "method", "model"])
        .agg(
            final_best=("final_best", "mean"),
            gap_pct=("final_gap_pct", "mean"),
            r90=("rounds_to_90pct", lambda s: s.mean(skipna=True)),
            r95=("rounds_to_95pct", lambda s: s.mean(skipna=True)),
            round_s=("mean_round_s", "mean"),
            cv_r2=("final_cv_r2", "mean"),
        )
        .reset_index()
    )
    print("\n=== summary (mean over seeds) ===")
    print(agg.to_string(index=False))
    agg.to_csv(RESULTS / f"summary{args.suffix}.csv", index=False)


if __name__ == "__main__":
    main()
