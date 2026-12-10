"""M5 visualization — correlation matrix math and headless figure rendering.

Everything here is headless and testable without a UI (Agg-safe); the
Streamlit layer (page layout, widgets, captions) lives in webapp.py.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import matplotlib
import matplotlib.figure
import numpy as np
import pandas as pd

from formulab.spec import CategoricalSpec, StudySpec


def _ordinal_indices(spec: StudySpec) -> dict[str, dict[str, int]]:
    """name -> {level: index} for ordinal categorical predictors (0..k-1)."""
    return {
        p.name: {level: i for i, level in enumerate(p.levels)}
        for p in spec.predictors
        if isinstance(p, CategoricalSpec) and p.ordered
    }


def _design_matrix(spec: StudySpec, frame: pd.DataFrame) -> tuple[list[str], np.ndarray]:
    """Encoded design matrix for the correlatable variables.

    Returns ``(names, X)``: variable names in matrix order (predictors in
    spec order, then responses) and ``X`` the float column stack aligned to
    them. Unordered categorical predictors are excluded entirely (Chris,
    2026-12-09); ordinal levels encode 0..k-1.
    """
    names = [
        p.name
        for p in spec.predictors
        if not (isinstance(p, CategoricalSpec) and not p.ordered)
    ]
    names += list(spec.response_names)
    ordinal = _ordinal_indices(spec)
    columns = []
    for name in names:
        col = frame[name].to_numpy()
        if name in ordinal:
            index = ordinal[name]
            col = np.array([index[v] for v in col], dtype=float)
        else:
            col = col.astype(float)
        columns.append(col)
    return names, np.column_stack(columns)


def _pearson_matrix(X: np.ndarray) -> np.ndarray:
    """Pairwise-complete Pearson correlation matrix.

    Each pair (i, j) is computed over the rows where both columns are
    finite (pandas ``.corr()`` semantics): NaN response cells from failed
    runs drop out per-pair instead of poisoning the whole matrix. Pairs
    with fewer than two complete observations, and zero-variance columns,
    are neutral zeros.
    """
    k = X.shape[1]
    R = np.zeros((k, k))
    finite = np.isfinite(X)
    for i in range(k):
        for j in range(i, k):
            mask = finite[:, i] & finite[:, j]
            n = int(mask.sum())
            if n < 2:
                continue
            xi, xj = X[mask, i], X[mask, j]
            si, sj = xi.std(), xj.std()
            if si > 0 and sj > 0:
                r = float((xi - xi.mean()) @ (xj - xj.mean())) / (n * si * sj)
                R[i, j] = r
                R[j, i] = r
    return R


def correlation_matrix(spec: StudySpec, frame: pd.DataFrame) -> tuple[list[str], np.ndarray]:
    """Pearson r matrix for the study's correlatable variables.

    Returns ``(names, R)``: ``names`` lists included variables in order
    (predictors in spec order, then responses) and ``R`` is the symmetric
    Pearson correlation matrix aligned to ``names``.
    """
    names, X = _design_matrix(spec, frame)
    return names, _pearson_matrix(X)


def correlation_figure(spec: StudySpec, frame: pd.DataFrame) -> matplotlib.figure.Figure:
    """N×N correlation matrix figure (approved M5 mockup 1 design).

    Diagonal = per-variable distribution (histogram); lower triangle =
    Pearson r cell colored on the flipped RdBu scale (blue = positive,
    red = negative — Chris, 2026-12-09) with the r value as text; upper
    triangle = scatter of the pair. Degenerate columns (empty, all-NaN)
    render as blank cells instead of raising.
    """
    names, X = _design_matrix(spec, frame)
    n = len(names)
    fig = matplotlib.figure.Figure(figsize=(2.2 * n + 0.5, 2.0 * n + 0.5))
    cmap = matplotlib.colormaps["RdBu"]
    _, R = correlation_matrix(spec, frame)
    for i in range(n):
        for j in range(n):
            ax = fig.add_subplot(n, n, i * n + j + 1)
            ax.set_xticks([])
            ax.set_yticks([])
            for spine in ax.spines.values():
                spine.set_color("#cccccc")
            if i == j:
                col = X[:, i]
                col = col[np.isfinite(col)]
                ax.hist(col, bins=10, color="#4C78A8", edgecolor="white", linewidth=0.5)
            elif i > j:
                v = R[i, j]
                ax.set_facecolor(cmap((v + 1) / 2 * 0.85 + 0.075))
                ax.text(
                    0.5, 0.5, f"{v:+.2f}", ha="center", va="center",
                    fontsize=10, fontweight="bold",
                    color="white" if abs(v) > 0.55 else "#222222",
                )
            else:
                xi, xj = X[:, i], X[:, j]
                mask = np.isfinite(xi) & np.isfinite(xj)
                ax.scatter(xj[mask], xi[mask], s=14, alpha=0.55,
                           color="#4C78A8", edgecolor="none")
    for j in range(n):
        fig.axes[j].set_title(names[j], fontsize=10, fontweight="bold")
    for i in range(n):
        fig.axes[i * n].set_ylabel(names[i], fontsize=10, fontweight="bold",
                                    rotation=90, labelpad=6)
    fig.tight_layout()
    return fig


# --------------------------------------------------------------------------
# response-profile view: extraction from iteration records / runs
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class CandidateProfile:
    """One proposed candidate from the latest optimization batch.

    ``predicted`` maps response name -> (mean, std); formula responses
    carry std 0 (exact by construction).
    """

    run_id: str
    kind: str  # optimal | exploratory
    score: float
    predicted: dict[str, tuple[float, float]] = field(default_factory=dict)


def candidate_profiles(records: list[dict]) -> list[CandidateProfile]:
    """Candidates from the newest iteration record that carries any.

    ``records`` are the store's iteration audit rows in append order.
    Scans newest-first so a trailing record without candidates (schema
    evolution, manual edit) falls back to the previous batch, mirroring
    the ``last_theta`` convention.
    """
    for rec in reversed(records):
        cands = rec.get("candidates") or []
        if cands:
            return [
                CandidateProfile(
                    run_id=str(c["run_id"]),
                    kind=str(c.get("kind", "")),
                    score=float(c.get("score", 0.0)),
                    predicted={
                        r: (float(ms[0]), float(ms[1])) for r, ms in c.get("predicted", {}).items()
                    },
                )
                for c in cands
            ]
    return []


def training_by_response(runs) -> dict[str, np.ndarray]:
    """response name -> finite observed values, in encounter order.

    ``runs`` is any iterable of ``formulab.dataset.Run``; None/NaN
    response cells are dropped per value (pairwise, like the correlation
    matrix).
    """
    out: dict[str, list[float]] = {}
    for run in runs:
        for name, value in run.responses.items():
            if value is not None and not (isinstance(value, float) and math.isnan(value)):
                out.setdefault(name, []).append(float(value))
    return {name: np.asarray(vals) for name, vals in out.items()}