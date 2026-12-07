"""Multi-response acquisition scores: exploitation (desirability) + exploration."""

from __future__ import annotations

from collections.abc import Mapping

import numpy as np

from formulab.candidates import expected_improvement  # noqa: F401  (re-exported)
from formulab.model import SurrogateModel
from formulab.spec import ResponseSpec


def _scale(model: SurrogateModel) -> float:
    ptp = float(np.ptp(model.y))
    return ptp if ptp > 1e-12 else 1.0


def desirability(rspec: ResponseSpec, model: SurrogateModel, mean: np.ndarray) -> np.ndarray:
    """Per-response desirability in [0, 1] from predicted means only.

    maximize/minimize: linear normalization against the observed data range.
    target: 1 inside [target-band, target+band], linear decay to 0 one band-width
    beyond each edge.
    """
    mean = np.asarray(mean, dtype=float)
    if rspec.direction == "target":
        t = rspec.target if rspec.target is not None else float(np.mean(model.y))
        b = rspec.band if rspec.band and rspec.band > 0 else _scale(model) / 4.0
        lo, hi = t - b, t + b
        d = np.ones_like(mean)
        below = mean < lo
        above = mean > hi
        d[below] = np.clip((mean[below] - (lo - b)) / b, 0.0, 1.0)
        d[above] = np.clip(((hi + b) - mean[above]) / b, 0.0, 1.0)
        return d

    ymin, ymax = float(np.min(model.y)), float(np.max(model.y))
    if ymax - ymin < 1e-12:
        return np.ones_like(mean)
    if rspec.direction == "maximize":
        return np.clip((mean - ymin) / (ymax - ymin), 0.0, 1.0)
    # minimize
    return np.clip((ymax - mean) / (ymax - ymin), 0.0, 1.0)


def composite_desirability(
    responses: list[ResponseSpec], models: Mapping[str, SurrogateModel], Xq: np.ndarray
) -> np.ndarray:
    """Weighted arithmetic mean of per-response desirabilities at query points.

    Drives multi-objective *optimal* picks: it ranks regions by how good the
    predicted trade-off is (the Pareto-compromise surface), which EI-based
    scoring does not — EI only sees "chance to beat current best" and collapses
    toward zero once data is dense.
    """
    active = [r for r in responses if r.role == "optimize" and r.weight > 0]
    if not active:
        raise ValueError("no optimize-role responses with positive weight")
    wsum = sum(r.weight for r in active)
    out = np.zeros(len(Xq))
    for r in active:
        mean, _ = models[r.name].predict(Xq)
        out += r.weight * desirability(r, models[r.name], mean)
    return out / wsum


def exploratory_score(
    responses: list[ResponseSpec],
    models: Mapping[str, SurrogateModel],
    Xq: np.ndarray,
    X_obs_enc: np.ndarray | None = None,
) -> np.ndarray:
    """Exploration signal: max of normalized predictive std and input-space sparsity.

    Pure GP-UCB is unreliable at small n — a large learned length scale makes the
    kernel overconfident in data gaps (it assumes smoothness). The distance term
    (distance to nearest observation, in units of median NN spacing) guarantees
    that regions far from all data are always exploration-worthy.

    For ensemble models the uncertainty term is the max across member stds
    (``member_stds``): explore should chase regions where *any* member is
    uncertain. Single-GP mode is unaffected (one member -> max is identity).
    """
    active = [r for r in responses if r.role == "optimize" and r.weight > 0]
    if not active:
        raise ValueError("no optimize-role responses with positive weight")
    out = np.zeros(len(Xq))
    for r in active:
        model = models[r.name]
        std = model.member_stds(Xq).max(axis=0)
        out = np.maximum(out, std / _scale(model))

    if X_obs_enc is not None and len(X_obs_enc) >= 2:
        # median nearest-neighbor spacing of observations (standardized space)
        diff = X_obs_enc[:, None, :] - X_obs_enc[None, :, :]
        d = np.sqrt((diff**2).sum(axis=2))
        np.fill_diagonal(d, np.inf)
        nn = d.min(axis=1)
        spacing = float(np.median(nn))
        if spacing > 0:
            dist = np.linalg.norm(Xq[:, None, :] - X_obs_enc[None, :, :], axis=2).min(axis=1)
            # capped so "far from data" saturates instead of always pushing picks
            # to the farthest corner — gaps between clusters win over empty corners
            out = np.maximum(out, np.minimum(dist / spacing, 2.0))
    return out
