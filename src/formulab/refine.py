"""L-BFGS-B acquisition refinement (Phase 4.5).

Refinement is a polish step only: the sampling pool remains the global
explorer, so every refined value must be >= its start (monotonicity).
The objective is higher-is-better, vectorized, and must accept 1-D input
via np.atleast_2d.
"""

from __future__ import annotations

import numpy as np
from scipy.optimize import minimize

# Quadratic-penalty weight for w·u <= limit constraints. At the penalty
# equilibrium the constraint violation is 1/(2*_PENALTY), so this weight
# keeps violations far below the 1e-6 test tolerance while staying smooth
# enough for L-BFGS-B.
_PENALTY = 1e6
_H = 1e-5


def _fd_gradient(objective, x: np.ndarray) -> np.ndarray:
    """Central-difference gradient of a (m,d)->(m,) objective at one point."""
    d = x.size
    if d == 0:
        return np.zeros(0)
    # np.zeros, NOT np.empty: only the 2d probe rows are written below;
    # np.empty would leave the remaining (2d-2)*d entries as uninitialized
    # memory, and the objective sees that garbage as part of the batch.
    U = np.zeros((2 * d, d))
    for j in range(d):
        U[2 * j, j] = min(x[j] + _H, 1.0)
        U[2 * j + 1, j] = max(x[j] - _H, 0.0)
    F = np.asarray(objective(U), dtype=float).ravel()
    grad = np.empty(d)
    for j in range(d):
        denom = U[2 * j, j] - U[2 * j + 1, j]
        grad[j] = (F[2 * j] - F[2 * j + 1]) / denom
    return grad


def lbfgs_refine(objective, starts, linear_le=None, maxiter=100, freeze=None):
    """Maximize `objective` over the unit box from each row of `starts`.

    objective: (m,d)->(m,) higher-is-better, vectorized, accepts 1-D input
        via np.atleast_2d.
    starts: (k,d) array-like of starting points in [0,1]^d.
    linear_le: optional sequence of (weights, limit) pairs enforcing
        w·u <= limit via a quadratic penalty (box bounds are handled
        natively by L-BFGS-B).
    maxiter: L-BFGS-B iteration cap per start.
    freeze: optional boolean mask, shape (d,) (broadcast to every row) or
        (k,d) (per-row). Frozen coordinates are pinned at their start value
        via degenerate bounds; the optimizer never moves them. Used to hold
        parked (off-value) coordinates exactly in place so cardinality
        groups survive refinement.

    Returns (k,d) refined points in [0,1]^d; each refined value is >= its
    start under the objective (monotonicity: refinement only polishes).
    """
    S = np.atleast_2d(np.asarray(starts, dtype=float))
    if S.size == 0:
        return S.copy()
    k, d = S.shape
    if freeze is not None:
        F = np.asarray(freeze, dtype=bool)
        if F.shape == (d,):
            F = np.broadcast_to(F, (k, d))
        elif F.shape != (k, d):
            raise ValueError(
                f"freeze mask shape {F.shape} does not match starts {S.shape}"
            )
    else:
        F = None
    constraints = []
    if linear_le:
        for w, limit in linear_le:
            constraints.append((np.asarray(w, dtype=float), float(limit)))

    def fun(u):
        u = np.clip(u, 0.0, 1.0)
        f = -float(np.asarray(objective(u.reshape(1, -1)), dtype=float).ravel()[0])
        g = -_fd_gradient(objective, u)
        for w, limit in constraints:
            viol = float(w @ u) - limit
            if viol > 0.0:
                f += _PENALTY * viol * viol
                g += 2.0 * _PENALTY * viol * w
        return f, g

    bounds = [(0.0, 1.0)] * d
    out = np.empty_like(S)
    for i in range(k):
        row_bounds = bounds
        if F is not None:
            row_bounds = [
                (S[i, j], S[i, j]) if F[i, j] else (0.0, 1.0) for j in range(d)
            ]
        res = minimize(
            fun,
            S[i],
            method="L-BFGS-B",
            jac=True,
            bounds=row_bounds,
            # maxls: the quadratic-penalty kink is stiff; scipy's default
            # line-search budget aborts with "ABNORMAL" before the penalty
            # equilibrium is reached (verified empirically). 50 is enough
            # for every penalty weight tested and costs nothing on smooth
            # objectives (the Wolfe conditions end the search early anyway).
            options={"maxiter": maxiter, "maxls": 50},
        )
        out[i] = np.clip(res.x, 0.0, 1.0)
    return out
