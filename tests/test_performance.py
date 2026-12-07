"""NFR-2 performance regression guard (PRD §6; relaxed 2026-12-07).

Target scale = n <= 200 training rows, d = 15 predictors, m = 10 responses
(the synthetic stress study).

History: the original NFR-2 required < 5 s/round. Chris relaxed it on
2026-12-07 (quality over speed): in lab-in-the-loop formulation work the
physical experiments (hours-days) dominate turnaround, so per-round compute
latency is a regression tripwire, not a product requirement. The guard's
job is to catch silent cost-structure regressions (e.g. a reintroduced
per-fold optimizer multiplier or lost parallel fits).

Timing tests are machine-dependent by nature: if this one flakes,
check system load before suspecting a code regression.
"""

from __future__ import annotations

import time

import numpy as np

from formulab import benchmarks as bench

#: Regression guard: mean round time at target scale must stay under this.
REGRESSION_GUARD_S = 30.0


def test_stress_round_mean_under_regression_guard():
    """Mean simulated-lab round time at target scale must stay under the guard."""
    spec, df = bench.make_stress_study(n=200)
    assert len(spec.predictors) == 15
    assert len(spec.response_names) == 10

    round_times = []
    for seed in range(3):
        t0 = time.perf_counter()
        bench.simulate(
            spec, df, seed=seed, method="formulab",
            n_init=200, rounds=1, n_optimal=3, n_explore=1,
        )
        round_times.append(time.perf_counter() - t0)

    mean_s = float(np.mean(round_times))
    assert mean_s < REGRESSION_GUARD_S, (
        f"performance regression: mean round {mean_s:.2f}s >= "
        f"{REGRESSION_GUARD_S:.0f}s at target scale "
        f"(per-seed: {[round(t, 1) for t in round_times]}s)"
    )
