"""M5 visualization — correlation matrix math and headless figure rendering.

Everything here is headless and testable without a UI (Agg-safe); the
Streamlit layer (page layout, widgets, captions) lives in webapp.py.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass, field

import altair as alt
import matplotlib
import matplotlib.figure
import numpy as np
import pandas as pd
from scipy import stats as sp_stats
from scipy.cluster import hierarchy
from scipy.spatial.distance import squareform
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import RBF, ConstantKernel, WhiteKernel

from formulab.spec import CategoricalSpec, ResponseSpec, StudySpec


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
    # Bound the total figure size: the unbounded 2.2in-per-variable sizing
    # blew past Streamlit's websocket message limit on wide studies
    # (Chris, 2026-12-10 — "image is too big for streamlit to display").
    fig_w = min(2.2 * n + 0.5, 16.0)
    fig_h = min(2.0 * n + 0.5, 16.0)
    fig = matplotlib.figure.Figure(figsize=(fig_w, fig_h))
    cell = fig_w / max(n, 1)  # inches per cell column once capped
    fs = 10.0 if cell >= 2.0 else max(5.0, cell * 4.5)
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
                    fontsize=fs, fontweight="bold",
                    color="white" if abs(v) > 0.55 else "#222222",
                )
            else:
                xi, xj = X[:, i], X[:, j]
                mask = np.isfinite(xi) & np.isfinite(xj)
                ax.scatter(xj[mask], xi[mask], s=14, alpha=0.55,
                           color="#4C78A8", edgecolor="none")
    for j in range(n):
        fig.axes[j].set_title(names[j], fontsize=fs, fontweight="bold")
    for i in range(n):
        fig.axes[i * n].set_ylabel(names[i], fontsize=fs, fontweight="bold",
                                    rotation=90, labelpad=6)
    fig.tight_layout()
    return fig


# --------------------------------------------------------------------------
# response-profile view: extraction from iteration records / runs
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class CandidateProfile:
    """One proposed candidate from an optimization batch.

    ``predicted`` maps response name -> (mean, std); formula responses
    carry std 0 (exact by construction). ``values`` carries the candidate's
    predictor inputs (Chris, 2026-12-15): the comparison table must be able
    to show what produced each prediction, and the inputs survive app
    restarts via the persisted iteration audit trail. ``generation`` is the
    iteration number of the audit record the candidate came from (0 for
    legacy records without one).
    """

    run_id: str
    kind: str  # optimal | exploratory
    score: float
    predicted: dict[str, tuple[float, float]] = field(default_factory=dict)
    values: dict[str, float | str] = field(default_factory=dict)
    generation: int = 0


def _profile_from(c: dict, generation: int) -> CandidateProfile:
    """One persisted candidate dict -> CandidateProfile tagged with its generation."""
    return CandidateProfile(
        run_id=str(c["run_id"]),
        kind=str(c.get("kind", "")),
        score=float(c.get("score", 0.0)),
        predicted={
            r: (float(ms[0]), float(ms[1])) for r, ms in c.get("predicted", {}).items()
        },
        values=dict(c.get("values") or {}),
        generation=generation,
    )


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
            gen = int(rec.get("iteration", 0) or 0)
            return [_profile_from(c, gen) for c in cands]
    return []


def all_candidate_profiles(records: list[dict]) -> list[CandidateProfile]:
    """Every candidate across every iteration record, oldest generation first.

    Chris, 2026-12-16: the Response profiles view must show ALL generations,
    not just the latest batch. Each profile carries ``generation`` = the
    record's iteration number (0 for legacy records without one) so the UI
    can filter by generation and kind.
    """
    out: list[CandidateProfile] = []
    for rec in records:
        gen = int(rec.get("iteration", 0) or 0)
        for c in rec.get("candidates") or []:
            out.append(_profile_from(c, gen))
    return out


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


_DIR_GLYPH = {"maximize": "↑", "minimize": "↓", "target": "◎"}


def _response_label(rs) -> str:
    """Display label for a response: name + direction glyph + ƒ marker."""
    glyph = "◇" if rs.role == "monitor" else _DIR_GLYPH.get(rs.direction, "")
    label = f"{rs.name} {glyph}"
    if rs.formula is not None:
        label += " ƒ"
    return label


def profile_summary_frame(
    profiles: list[CandidateProfile], spec: StudySpec, include_inputs: bool = False
) -> pd.DataFrame:
    """Candidate × response comparison table (native view).

    Rows = candidates (in the order given — oldest generation first when
    built from ``all_candidate_profiles``); columns = generation, run_id,
    kind, score, then one numeric column per response holding the predicted
    mean. Missing predictions become NaN (blank cells). With
    ``include_inputs`` a column per predictor carries the candidate's input
    value (NaN when the persisted record lacks it), so candidates can be
    compared side by side (Chris, 2026-12-15).
    """
    labels = [_response_label(rs) for rs in spec.responses]
    pred_names = [p.name for p in spec.predictors]
    cols = (["generation", "run_id", "kind", "score"]
            + (pred_names if include_inputs else []) + labels)
    if not profiles:
        return pd.DataFrame(columns=cols)
    rows = []
    for p_ in profiles:
        row = {"generation": p_.generation, "run_id": p_.run_id,
               "kind": p_.kind, "score": p_.score}
        if include_inputs:
            for name in pred_names:
                row[name] = p_.values.get(name, float("nan"))
        for rs, lab in zip(spec.responses, labels, strict=True):
            ms = p_.predicted.get(rs.name)
            row[lab] = float("nan") if ms is None else float(ms[0])
        rows.append(row)
    return pd.DataFrame(rows, columns=cols)


_BOX_COLOR = "#64B5F6"
_PRED_COLOR = "#FF5252"
_BAND_COLOR = "#4ADE80"
_STRIP_HEIGHT = 80
_Y_LABEL_AXIS = alt.Axis(labelFontSize=16)
_BOX_WIDTH = 28  # px thickness of the training box + whisker caps (Chris 2026-12-16)
_POINT_SIZE = 240  # Altair point area in px^2: diameter 2x the 60 default (Chris 2026-12-16)
# Explicit chart width for nested compositions (vconcat-of-layers). Chris
# 2026-12-17: stretched nested compositions overflow the container — the
# frontend forces the plot area to container width and vega axis decorations
# add ~50px on top, making the main area horizontally scrollable. A bounded
# explicit width (rendered with width="content") keeps the chart inside the
# main area at any reasonable window size.
_CHART_WIDTH = 700
_WHISKER_STROKE = 4  # px whisker-line thickness, boxplot `rule` (Chris 2026-12-16)
_CI_RULE_SIZE = 3  # px prediction-interval bar thickness (Chris 2026-12-16)


def response_profile_chart(
    spec: StudySpec,
    profile: CandidateProfile,
    training: dict[str, np.ndarray],
    responses: Sequence[ResponseSpec] | None = None,
    width: int | None = _CHART_WIDTH,
) -> alt.VConcatChart:
    """Faceted profile chart: one horizontal strip per response, in spec order.

    Each strip gets its own x scale (vconcat + independent resolve), so
    responses with wildly different magnitudes each get room to breathe.
    Per strip (Chris, 2026-12-16 layer order, bottom -> top): target band,
    a widened training boxplot with whisker caps, the red 95% CI rule (skipped
    when the interval is degenerate — formula responses are exact), then ALL
    points last (target centre point, predicted point on top) so no mark can
    overlap a point and block its hover tooltip.

    ``responses`` optionally restricts the drawn strips to a subset (given
    order) — the two-column layout draws the responses in two halves, one
    vconcat per column (Chris 2026-12-17). ``width`` bounds each strip's
    plot area; ``None`` switches to responsive mode: no fixed strip width and
    a top-level ``autosize: fit-x``, so the total SVG width (plot area + axis
    decorations) matches the container — the two side-by-side column charts
    then sum to the same width as the stretch dataframe above them (Chris
    2026-12-17).
    """
    strips = [
        _profile_strip_chart(rs, profile, training, width=width)
        for rs in (spec.responses if responses is None else responses)
    ]
    # Responsive mode (width=None): top-level autosize fit-x makes the total
    # SVG width (plot area + axis decorations) match the container.
    autosize = (
        None if width is not None
        else {"type": "fit-x", "contains": "padding"}
    )
    return alt.vconcat(
        *strips, spacing=30, **({} if autosize is None else {"autosize": autosize})
    ).resolve_scale(x="independent", y="independent")


def _tukey_whisker_ends(values: np.ndarray) -> tuple[float, float]:
    """(low, high) whisker ends: most extreme values within the 1.5·IQR fences.

    Matches the boxplot mark's Tukey whiskers, so cap ticks drawn at these x
    positions land exactly on the whisker ends (Chris, 2026-12-16).
    """
    q1, q3 = (float(v) for v in np.percentile(values, [25, 75]))
    iqr = q3 - q1
    lo_fence, hi_fence = q1 - 1.5 * iqr, q3 + 1.5 * iqr
    return float(values[values >= lo_fence].min()), float(values[values <= hi_fence].max())


def _profile_strip_chart(
    rs: ResponseSpec,
    profile: CandidateProfile,
    training: dict[str, np.ndarray],
    width: int | None = _CHART_WIDTH,
) -> alt.Chart:
    """One response's strip.

    Layer order (bottom -> top), per Chris 2026-12-16 (round 3): target
    band; training boxplot (widened) + whisker caps + invisible hover
    overlay; prediction interval; then ALL points last (target point, then
    predicted point on top) so no mark can overlap a point and block its
    hover tooltip.
    """
    label = _response_label(rs)
    layers: list[alt.Chart] = []
    target_point: alt.Chart | None = None
    # --- targets: band at the bottom; the target POINT joins the points-last
    # stack at the end of the layer list ---
    if rs.direction == "target" and rs.target is not None and rs.band is not None:
        layers.append(
            alt.Chart(alt.Data(values=[{
                "g": label, "lo": rs.target - rs.band, "hi": rs.target + rs.band,
            }]))
            .mark_rect(color=_BAND_COLOR, opacity=0.1)
            .encode(
                x=alt.X("lo:Q"),
                x2=alt.X2("hi:Q"),
                y=alt.Y("g:N", axis=_Y_LABEL_AXIS),
                tooltip=[
                    alt.Tooltip("lo:Q", title=f"band low of {label}"),
                    alt.Tooltip("hi:Q", title=f"band high of {label}"),
                ],
            )
        )
        target_point = (
            alt.Chart(alt.Data(values=[{"g": label, "target": rs.target}]))
            .mark_point(color=_BAND_COLOR, filled=True, size=_POINT_SIZE, opacity=1)
            .encode(
                x=alt.X("target:Q"),
                y=alt.Y("g:N", axis=_Y_LABEL_AXIS),
                tooltip=[alt.Tooltip("target:Q", title=f"target of {label}")],
            )
        )
    # --- training data: boxplot + whisker caps + hover overlay ---
    tr = np.asarray(training.get(rs.name, np.array([])), dtype=float)
    tr = tr[np.isfinite(tr)]
    if len(tr):
        rows = [{"g": label, "value": float(v)} for v in tr]
        layers.append(
            alt.Chart(alt.Data(values=rows))
            .mark_boxplot(color=_BOX_COLOR, opacity=0.5, size=_BOX_WIDTH,
                          rule={"strokeWidth": _WHISKER_STROKE})
            .encode(
                x=alt.X("value:Q", title=None),
                y=alt.Y("g:N", title=None, axis=_Y_LABEL_AXIS),
                tooltip=[
                    alt.Tooltip("max_value:Q", title=f"Max of {label} (training set)"),
                    alt.Tooltip("upper_box_value:Q", title=f"Q3 of {label} (training set)"),
                    alt.Tooltip("mid_box_value:Q", title=f"Median of {label} (training set)"),
                    alt.Tooltip("lower_box_value:Q", title=f"Q1 of {label} (training set)"),
                    alt.Tooltip("min_value:Q", title=f"Min of {label} (training set)"),
                ],
            )
        )
        # whisker caps: tick marks at the Tukey whisker ends (Chris, 2026-12-16)
        wlo, whi = _tukey_whisker_ends(tr)
        layers.append(
            alt.Chart(alt.Data(values=[{"g": label, "w": wlo}, {"g": label, "w": whi}]))
            .mark_tick(color=_BOX_COLOR, opacity=1.0, size=_BOX_WIDTH, thickness=2)
            .encode(x=alt.X("w:Q", title=None), y=alt.Y("g:N", title=None, axis=_Y_LABEL_AXIS))
        )
        # vega compiles the boxplot mark into sub-marks, and some of them keep
        # vega's default tooltips ("Max of null") no matter what the layer
        # encodes. An invisible overlay rect spanning min..max guarantees the
        # named tooltip across the whole box and its whiskers.
        q0, q1, q2, q3, q4 = (float(v) for v in np.percentile(tr, [0, 25, 50, 75, 100]))
        layers.append(
            alt.Chart(alt.Data(values=[{
                "g": label,
                "min_value": q0, "lower_box_value": q1, "mid_box_value": q2,
                "upper_box_value": q3, "max_value": q4,
            }]))
            .mark_rect(color=_BOX_COLOR, opacity=0.0)
            .encode(
                x=alt.X("min_value:Q"),
                x2=alt.X2("max_value:Q"),
                y=alt.Y("g:N", axis=_Y_LABEL_AXIS),
                tooltip=[
                    alt.Tooltip("max_value:Q", title=f"Max of {label} (training set)"),
                    alt.Tooltip("upper_box_value:Q", title=f"Q3 of {label} (training set)"),
                    alt.Tooltip("mid_box_value:Q", title=f"Median of {label} (training set)"),
                    alt.Tooltip("lower_box_value:Q", title=f"Q1 of {label} (training set)"),
                    alt.Tooltip("min_value:Q", title=f"Min of {label} (training set)"),
                ],
            )
        )
    ms = profile.predicted.get(rs.name)
    predicted_point: alt.Chart | None = None
    if ms is not None:
        mean, std = float(ms[0]), float(ms[1])
        # prediction interval under the points (Chris 2026-12-16 round 3)
        if std > 0:
            layers.append(
                alt.Chart(alt.Data(values=[{
                    "g": label, "mean": mean,
                    "lo": mean - 1.96 * std, "hi": mean + 1.96 * std,
                }]))
                .mark_rule(color=_PRED_COLOR, opacity=0.9, size=_CI_RULE_SIZE)
                .encode(
                    x=alt.X("lo:Q"),
                    x2=alt.X2("hi:Q"),
                    y=alt.Y("g:N", axis=_Y_LABEL_AXIS),
                    tooltip=[
                        alt.Tooltip("mean:Q", title=f"predicted mean of {label}"),
                        alt.Tooltip("lo:Q", title=f"95% CI low of {label}"),
                        alt.Tooltip("hi:Q", title=f"95% CI high of {label}"),
                    ],
                )
            )
        rows = [{"g": label, "mean": mean, "std": std, "n": len(tr)}]
        predicted_point = (
            alt.Chart(alt.Data(values=rows))
            .mark_point(color=_PRED_COLOR, filled=True, size=_POINT_SIZE, opacity=1)
            .encode(
                x=alt.X("mean:Q", title=None),
                y=alt.Y("g:N", title=None, axis=_Y_LABEL_AXIS),
                tooltip=[
                    alt.Tooltip("mean:Q", title="predicted mean"),
                    alt.Tooltip("std:Q", title="std"),
                    alt.Tooltip("n:Q", title="train n"),
                ],
            )
        )
    if not layers:
        # keep the strip (height + axis frame) alive when there is nothing to show
        layers = [
            alt.Chart(alt.Data(values=[])).mark_point()
            .encode(x=alt.X("value:Q"), y=alt.Y("g:N", axis=_Y_LABEL_AXIS))
        ]
    # --- ALL points are the last layer (Chris 2026-12-16 round 3): target
    # point, then predicted point on top. Nothing can overlap them and block
    # their hover tooltips. ---
    if target_point is not None:
        layers.append(target_point)
    if predicted_point is not None:
        layers.append(predicted_point)
    # width=None (responsive two-column mode, Chris 2026-12-17) must omit the
    # width property entirely — altair validates None against the schema.
    props = {"height": _STRIP_HEIGHT}
    if width is not None:
        props["width"] = width
    return alt.layer(*layers).properties(**props)


def _objective_utility(value: float, direction: str, target: float | None) -> float:
    """Map one objective value to a utility where higher is always better."""
    if direction == "maximize":
        return value
    if direction == "minimize":
        return -value
    if target is None:
        raise ValueError("target-direction objective requires a target value")
    return -abs(value - target)


def pareto_connects_front(objectives: Sequence[tuple[str, float | None]]) -> bool:
    """Whether a connecting line through the front is meaningful.

    The line is monotone only when the dominance space is exactly 2-D and
    fully directional (maximize/minimize). A target objective makes the raw
    2-D projection non-monotone (values sit on either side of the target),
    and 3+ objectives project non-monotone into any 2-D view — rings only.
    """
    return len(objectives) == 2 and all(d in ("maximize", "minimize") for d, _ in objectives)


def pareto_figure(
    spec: StudySpec,
    observed: Sequence[Sequence[float]],
    candidates: Sequence[Sequence[float]],
) -> matplotlib.figure.Figure:
    """Approved M5 mockup 4: Pareto front in response space.

    ``observed`` / ``candidates`` are objective-value tuples aligned with
    the spec's optimize-role responses (spec order). Fewer than two
    optimize responses yields a blank figure. Two fully-directional
    objectives get a connecting line through the front; three or more
    render C(m, 2) pairwise panels with gold rings only.
    """
    fig = matplotlib.figure.Figure()
    objs = [r for r in spec.responses if r.role == "optimize"]
    m = len(objs)
    if m < 2:
        return fig

    objectives = [(r.direction, r.target) for r in objs]
    points = [tuple(float(v) for v in p) for p in observed] + [
        tuple(float(v) for v in p) for p in candidates
    ]
    n_obs = len(observed)
    front = set(pareto_front_indices(points, objectives))

    # per-objective axis range; empty or constant dimensions get a sane span
    ranges = []
    for i in range(m):
        vals = [p[i] for p in points]
        if not vals:
            ranges.append((0.0, 1.0))
            continue
        lo, hi = min(vals), max(vals)
        if hi == lo:
            lo, hi = lo - 0.5, hi + 0.5
        pad = (hi - lo) * 0.08
        ranges.append((lo - pad, hi + pad))

    k = m * (m - 1) // 2
    pairs = [(i, j) for i in range(m) for j in range(i + 1, m)]
    ncols = k if k <= 4 else math.ceil(math.sqrt(k))
    nrows = math.ceil(k / ncols)
    fig = matplotlib.figure.Figure(
        figsize=(max(6.5, 2.8 * ncols + 1.2), max(5.0, 3.1 * nrows + 1.3))
    )
    gs = fig.add_gridspec(
        nrows, ncols, hspace=0.36, wspace=0.30,
        left=0.075, right=0.985, top=0.93, bottom=0.13,
    )

    connect = pareto_connects_front(objectives)
    for r, (i, j) in enumerate(pairs):
        ax = fig.add_subplot(gs[r // ncols, r % ncols])
        # target band shading on target-direction axes
        for axis_idx, is_x in ((i, True), (j, False)):
            rs = objs[axis_idx]
            if rs.direction == "target" and rs.target is not None and rs.band is not None:
                span = ax.axvspan if is_x else ax.axhspan
                span(rs.target - rs.band, rs.target + rs.band,
                     color="#2E8B57", alpha=0.10, zorder=0)
        xs = [p[i] for p in points]
        ys = [p[j] for p in points]
        if n_obs:
            ax.scatter(xs[:n_obs], ys[:n_obs], s=42, color="#4C78A8",
                       alpha=0.75, edgecolors="white", linewidths=0.5, zorder=3)
        if len(points) > n_obs:
            ax.scatter(xs[n_obs:], ys[n_obs:], s=110, marker="*",
                       color="#C82423", zorder=4)
        if front:
            fidx = sorted(front)
            ax.scatter([points[t][i] for t in fidx], [points[t][j] for t in fidx],
                       s=230, facecolors="none", edgecolors="#D4A017",
                       linewidths=1.7, zorder=5)
        if connect and len(front) >= 2:
            order = sorted(front, key=lambda t: points[t][i])
            ax.plot([points[t][i] for t in order], [points[t][j] for t in order],
                    color="#D4A017", lw=1.8, zorder=2)
        ax.set_xlabel(f"{objs[i].name} {_DIR_GLYPH.get(objs[i].direction, '')}", fontsize=8)
        ax.set_ylabel(f"{objs[j].name} {_DIR_GLYPH.get(objs[j].direction, '')}", fontsize=8)
        ax.set_title(
            f"{objs[i].name} {_DIR_GLYPH.get(objs[i].direction, '')} vs "
            f"{objs[j].name} {_DIR_GLYPH.get(objs[j].direction, '')}",
            fontsize=9, fontweight="bold", color="#222222",
        )
        ax.set_xlim(*ranges[i])
        ax.set_ylim(*ranges[j])
        ax.tick_params(labelsize=7)
        ax.grid(alpha=0.25)

    fig.text(
        0.5, 0.015,
        "gold ring = Pareto front member · blue ● = observed runs · red ★ = latest-batch "
        "candidates · dominance: ↑ higher · ↓ lower · ◎ closer to target",
        ha="center", fontsize=8, style="italic", color="#555555",
    )
    return fig


def pareto_front_indices(
    points: Sequence[Sequence[float]],
    objectives: Sequence[tuple[str, float | None]],
) -> list[int]:
    """Indices of the non-dominated points (Pareto front), in input order.

    ``points`` is a sequence of objective-value tuples aligned with
    ``objectives`` = ((direction, target|None), ...). A point is dominated
    when another point is at least as good on every objective (maximize:
    higher; minimize: lower; target: closer to target) and strictly better
    on at least one. Identical points never dominate each other.
    """
    if not points:
        return []
    utils = [
        tuple(_objective_utility(v, d, t) for v, (d, t) in zip(p, objectives))
        for p in points
    ]
    front: list[int] = []
    for i, ui in enumerate(utils):
        dominated = False
        for j, uj in enumerate(utils):
            if i == j:
                continue
            if all(b >= a for a, b in zip(ui, uj)) and any(b > a for a, b in zip(ui, uj)):
                dominated = True
                break
        if not dominated:
            front.append(i)
    return front

@dataclass(frozen=True)
class InputDependence:
    """Signed dependence of one response on one input (M5 mockup 5)."""

    name: str
    value: float
    metric: str  # "rho" = Spearman (continuous/ordinal), "eta" = correlation ratio (nominal)


def _correlation_ratio(groups: np.ndarray, values: np.ndarray) -> float:
    """eta = sqrt(between-group SS / total SS); 0.0 when total SS is 0."""
    grand = float(values.mean())
    ss_total = float(((values - grand) ** 2).sum())
    if ss_total <= 0:
        return 0.0
    ss_between = 0.0
    for g in np.unique(groups):
        mask = groups == g
        n_g = int(mask.sum())
        ss_between += n_g * (float(values[mask].mean()) - grand) ** 2
    return math.sqrt(ss_between / ss_total)


def input_dependence(
    spec: StudySpec, frame: pd.DataFrame, response_name: str
) -> list[InputDependence]:
    """Signed dependence of ``response_name`` on every input predictor.

    Continuous and ordinal inputs get a Spearman rho (ordinal levels encode
    0..k-1, same convention as the correlation view); unordered categorical
    inputs get a correlation ratio eta. Rows where the response is not finite
    are dropped; fewer than two finite response values yields ``[]``. Sorted
    by |value| descending (stable: ties keep spec order). Constant input
    columns score 0.0 (Spearman undefined).
    """
    if response_name not in frame.columns:
        return []
    col = frame[response_name].to_numpy(dtype=float)
    keep = np.isfinite(col)
    if int(keep.sum()) < 2:
        return []
    target = col[keep]
    ordinal = _ordinal_indices(spec)
    deps: list[InputDependence] = []
    for p in spec.predictors:
        raw = frame[p.name].to_numpy()[keep]
        if isinstance(p, CategoricalSpec) and not p.ordered:
            value = _correlation_ratio(raw, target)
            metric = "eta"
        else:
            if p.name in ordinal:
                index = ordinal[p.name]
                enc = np.array([index[v] for v in raw], dtype=float)
            else:
                enc = raw.astype(float)
            rho = pd.Series(enc).corr(pd.Series(target), method="spearman")
            value = 0.0 if not np.isfinite(rho) else float(rho)
            metric = "rho"
        deps.append(InputDependence(name=p.name, value=value, metric=metric))
    deps.sort(key=lambda d: -abs(d.value))
    return deps


def sensitivity_figure(
    spec: StudySpec, frame: pd.DataFrame, response_name: str
) -> matplotlib.figure.Figure:
    """Horizontal bars: signed dependence of a response on every input.

    One bar per predictor, sorted by |dependence| (input_dependence order,
    reversed so the strongest sits on top). Blue = positive, red = negative;
    each bar is annotated with its value and method tag (rho/eta). Blank
    figure when the response carries no dependence information.
    """
    deps = input_dependence(spec, frame, response_name)
    fig = matplotlib.figure.Figure()
    if not deps:
        return fig
    names = [d.name for d in deps][::-1]
    values = [d.value for d in deps][::-1]
    metrics = [d.metric for d in deps][::-1]
    ax = fig.add_subplot(111)
    colors = ["#4C78A8" if v >= 0 else "#C82423" for v in values]
    bars = ax.barh(names, values, color=colors, height=0.62)
    for bar, v, m in zip(bars, values, metrics):
        ax.text(
            v + (0.03 if v >= 0 else -0.03),
            bar.get_y() + bar.get_height() / 2,
            f"{v:+.2f} ({m})",
            va="center", ha="left" if v >= 0 else "right", fontsize=9,
        )
    ax.axvline(0, color="#888888", lw=0.8)
    ax.set_xlim(-1.08, 1.08)
    ax.set_title(f"Sensitivity — {response_name!r}", fontsize=11, weight="bold")
    ax.set_xlabel("signed dependence on input")
    ax.grid(axis="x", color="#dddddd", lw=0.6)
    ax.set_axisbelow(True)
    return fig


def _fix_value(arr: np.ndarray):
    """Median for numeric columns, mode for string columns.

    Returns the mode unchanged for string columns — GPR consumes only the
    numeric columns; string columns are fixed at their mode for display
    bookkeeping (the page never plots them as axes).
    """
    if arr.dtype.kind in "fi":
        return float(np.median(arr))
    vals, counts = np.unique(arr, return_counts=True)
    return vals[int(np.argmax(counts))]


def _axis_grid(col: np.ndarray, n: int = 90) -> np.ndarray:
    """Linspace over the column's range; +-0.5 pad when constant."""
    lo, hi = float(col.min()), float(col.max())
    if lo == hi:
        return np.linspace(lo - 0.5, hi + 0.5, n)
    return np.linspace(lo, hi, n)


def interaction_figure(
    spec: StudySpec,
    frame: pd.DataFrame,
    response_name: str,
    x_name: str,
    y_name: str,
) -> matplotlib.figure.Figure:
    """Filled-contour GP surrogate mean over two selected input axes.

    The surrogate is fit on the full predictor space; the two selected axes
    vary over their observed range while every other input is fixed at its
    median (numeric) or mode (categorical). Observed runs are overlaid.
    Blank figure when the response has fewer than two distinct finite values.
    """
    fig = matplotlib.figure.Figure()
    col = frame[response_name].to_numpy(dtype=float)
    keep = np.isfinite(col)
    target = col[keep]
    if target.size < 2 or len(np.unique(target)) < 2:
        return fig
    columns: dict[str, np.ndarray] = {}
    fit_names: list[str] = []
    for p in spec.predictors:
        arr = frame[p.name].to_numpy()
        if p.name in (x_name, y_name):
            columns[p.name] = arr[keep].astype(float)
            fit_names.append(p.name)
        elif arr.dtype.kind in "fi":
            # numeric (continuous or ordinal-encoded) — fix at median for the fit
            columns[p.name] = np.full(int(keep.sum()), float(np.median(arr)))
            fit_names.append(p.name)
        else:
            # nominal string column — not GPR-consumable; fixed at mode, unused
            columns[p.name] = np.full(int(keep.sum()), _fix_value(arr))
    X = np.column_stack([columns[n] for n in fit_names])
    gpr = GaussianProcessRegressor(
        kernel=ConstantKernel(1.0) * RBF(length_scale=3.0) + WhiteKernel(0.1),
        normalize_y=True, n_restarts_optimizer=2, random_state=0,
    )
    gpr.fit(X, target)
    gx = _axis_grid(columns[x_name])
    gy = _axis_grid(columns[y_name])
    GGx, GGy = np.meshgrid(gx, gy)
    n_grid = GGx.size
    grid = np.column_stack([
        GGx.ravel() if n == x_name
        else GGy.ravel() if n == y_name
        else np.full(n_grid, columns[n][0])
        for n in fit_names
    ])
    Z = gpr.predict(grid).reshape(GGx.shape)
    ax = fig.add_subplot(111)
    cf = ax.contourf(GGx, GGy, Z, levels=24, cmap="viridis", alpha=0.9)
    ax.contour(GGx, GGy, Z, levels=8, colors="white", linewidths=0.5, alpha=0.6)
    ax.scatter(
        columns[x_name], columns[y_name], s=34, color="#1a1a1a",
        edgecolors="white", linewidths=0.6, zorder=5, label="observed runs",
    )
    ax.set_xlabel(x_name)
    ax.set_ylabel(y_name)
    ax.set_title(
        f"Interaction surface — {response_name!r} over {x_name} × {y_name}",
        fontsize=11, weight="bold",
    )
    fig.colorbar(cf, ax=ax, shrink=0.85, pad=0.02)
    ax.legend(loc="upper right", framealpha=0.85, fontsize=9)
    return fig


# --------------------------------------------------------------------------
# Correlations v2 (Chris, 2026-12-16): significance indicators, the
# response-response and predictor-response tables, influence facets, and the
# interaction-pair leaderboard.
# --------------------------------------------------------------------------


def significance_p(r: float, n: int) -> float:
    """Two-sided p-value for a correlation r against the null r = 0.

    t-transform: ``t = |r| * sqrt((n - 2) / (1 - r^2))`` with ``df = n - 2``.
    Degenerate inputs are neutral (p = 1, never significant): non-finite r or
    ``n <= 2``. A perfect correlation (``|r| >= 1``) is p = 0.
    """
    try:
        rv = float(r)
    except (TypeError, ValueError):
        return 1.0
    if not math.isfinite(rv):
        return 1.0
    if n is None or int(n) <= 2:
        return 1.0
    if abs(rv) >= 1.0:
        return 0.0
    t = abs(rv) * math.sqrt((n - 2) / (1.0 - rv * rv))
    return float(2.0 * sp_stats.t.sf(t, int(n) - 2))


def significance_stars(p: float) -> str:
    """``***`` p<0.001 · ``**`` p<0.01 · ``*`` p<0.05 · ``""`` otherwise.

    Non-finite p is neutral (no stars).
    """
    try:
        pv = float(p)
    except (TypeError, ValueError):
        return ""
    if not math.isfinite(pv):
        return ""
    if pv < 0.001:
        return "***"
    if pv < 0.01:
        return "**"
    if pv < 0.05:
        return "*"
    return ""


def format_corr_cell(value, stars: str = "", signed: bool = True) -> str:
    """Display cell for a correlation-like value, e.g. ``+0.72***``.

    ``signed=False`` drops the leading sign (eta is non-negative). Non-finite
    values render as an empty string (blank cell).
    """
    try:
        v = float(value)
    except (TypeError, ValueError):
        return ""
    if not math.isfinite(v):
        return ""
    body = f"{v:+.2f}" if signed else f"{v:.2f}"
    return body + stars


def corr_cell_css(value) -> str:
    """pandas Styler CSS for a correlation-cell background.

    Blue = positive, red = negative (Chris, 2026-12-09; must not flip);
    saturation scales with |value|. Non-finite and zero values get no
    highlight (empty string).
    """
    try:
        v = float(value)
    except (TypeError, ValueError):
        return ""
    if not math.isfinite(v) or v == 0.0:
        return ""
    alpha = 0.10 + 0.75 * min(abs(v), 1.0)
    rgb = "76, 120, 168" if v > 0 else "200, 36, 35"
    return f"background-color: rgba({rgb}, {alpha:.3f})"


class CoherenceMap(dict):
    """pair -> coherence fraction, carrying the informative-response count.

    The fraction alone is ambiguous without its denominator: 1/17 reads
    differently when 17 responses are informative vs 2. ``n_responses`` is
    the count of responses carrying interaction signal (the denominator of
    every fraction in the map); 0 when the map is empty.
    """

    def __init__(self, *args, n_responses: int = 0):
        super().__init__(*args)
        self.n_responses = int(n_responses)


# Noise-band ladder for coherence, grounded in the exact Binomial(R, k/P)
# null (Chris, 2026-12-16): k counts how many informative responses rank the
# pair in their top-k leaderboard. k <= 3 is chance-level, k == 4 sits at
# the noise ceiling, k >= 5 is a mechanism candidate.
_COHERENCE_BAND_CSS = {
    "green": "background-color: rgba(46, 160, 67, 0.35)",
    "yellow": "background-color: rgba(212, 160, 23, 0.40)",
    "red": "background-color: rgba(200, 36, 35, 0.18)",
}


def coherence_band(value: float, n_responses: int) -> str:
    """Noise-band label for a coherence fraction: green/yellow/red/neutral.

    ``k = round(value * n_responses)`` is the count of informative responses
    whose top-k leaderboard contains the pair. Ladder: k >= 5 -> "green"
    (mechanism candidate), k == 4 -> "yellow" (noise ceiling), k <= 3 ->
    "red" (chance-level). "neutral" when there is no informative response
    to count against (n_responses <= 0) or the value is non-finite.
    """
    try:
        v = float(value)
    except (TypeError, ValueError):
        return "neutral"
    if not math.isfinite(v) or int(n_responses) <= 0:
        return "neutral"
    k = round(v * n_responses)
    if k >= 5:
        return "green"
    if k == 4:
        return "yellow"
    return "red"


def coherence_cell_css(value: float, n_responses: int) -> str:
    """pandas Styler background for a coherence cell, banded by count."""
    return _COHERENCE_BAND_CSS.get(coherence_band(value, n_responses), "")


# --------------------------------------------------------------------------- #
# Model performance panel (2026-12-17): latest CV R² + ARD length-scale
# relevance. Shaping is headless here; webapp.py renders + colors only.
# --------------------------------------------------------------------------- #

#: CV R² band thresholds — the correlation-table convention (Chris, 2026-12-17):
#: green >= 0.8, yellow 0.5-0.8, red < 0.5.
_BAND_RGB = {
    "green": (44, 160, 44),
    "yellow": (255, 200, 0),
    "red": (200, 36, 35),
}

#: GP length-scale bounds mirrored from model._make_kernel's (1e-2, 1e2).
_LS_LOWER = 1e-2
_LS_UPPER = 1e2


def band_cell_css(band: str) -> str:
    """pandas Styler background for a CV R² band label (corr_cell_css convention)."""
    rgb = _BAND_RGB.get(band)
    if rgb is None:
        return ""
    return f"background-color: rgba({rgb[0]}, {rgb[1]}, {rgb[2]}, 0.400)"


def _cv_r2_band(value: float) -> str:
    """Threshold band for a CV R² value: green >= 0.8, yellow >= 0.5, else red."""
    if value >= 0.8:
        return "green"
    if value >= 0.5:
        return "yellow"
    return "red"


def model_performance_frame(iters: list[dict]) -> pd.DataFrame:
    """Latest CV R² per response across the iteration audit trail.

    One row per response carrying at least one recorded CV R²: the value from
    the most recent record that has it, the change vs the previous record that
    had it (NaN when there is only one observation), and the threshold band.
    Ordered by latest value descending. Empty (but columned) frame when no
    record carries cv_r2.
    """
    cols = ["Response", "Latest CV R²", "Δ vs previous", "Band"]
    history: dict[str, list[float]] = {}
    for rec in iters:  # chronological
        for name, value in (rec.get("cv_r2") or {}).items():
            # The CLI stores None where CV R² was NaN (fewer than 4 training
            # rows) — skip those entries instead of float(None).
            if value is None:
                continue
            history.setdefault(name, []).append(float(value))
    if not history:
        return pd.DataFrame(columns=cols)
    rows = []
    for name, values in history.items():
        latest = values[-1]
        delta = values[-1] - values[-2] if len(values) > 1 else float("nan")
        rows.append({"Response": name, "Latest CV R²": latest,
                     "Δ vs previous": delta, "Band": _cv_r2_band(latest)})
    frame = pd.DataFrame(rows, columns=cols)
    return frame.sort_values("Latest CV R²", ascending=False).reset_index(drop=True)


def ard_relevance_frame(theta_map: dict[str, list[float]],
                        predictor_names: list[str]) -> pd.DataFrame:
    """ARD length-scale relevance per response from recorded GP thetas.

    Theta layout (composite kernel ConstantKernel * base + WhiteKernel):
    [log(constant), log(ls_1..d), log(noise)] — d+2 entries. Length scales
    are exponentiated back to linear space; Relevance is the share of inverse
    length scales within a response (sums to 1 per response — a short length
    scale means that dimension matters more); At bound flags scales pinned at
    the (1e-2, 1e2) kernel bounds. Raises ValueError on a layout mismatch.
    """
    cols = ["Response", "Predictor", "Length scale", "Relevance", "At bound"]
    if not theta_map:
        return pd.DataFrame(columns=cols)
    d = len(predictor_names)
    rows = []
    for response, theta in theta_map.items():
        if len(theta) != d + 2:
            raise ValueError(
                f"theta layout mismatch for {response!r}: expected {d + 2} "
                f"entries (constant + {d} length scales + noise), got {len(theta)}"
            )
        lengths = [math.exp(t) for t in theta[1:1 + d]]
        inverses = [1.0 / ls for ls in lengths]
        total = sum(inverses)
        for name, ls, inv in zip(predictor_names, lengths, inverses):
            if ls <= _LS_LOWER * (1 + 1e-6):
                at_bound = "lower"
            elif ls >= _LS_UPPER * (1 - 1e-6):
                at_bound = "upper"
            else:
                at_bound = ""
            rows.append({"Response": response, "Predictor": name,
                         "Length scale": ls, "Relevance": inv / total,
                         "At bound": at_bound})
    return pd.DataFrame(rows, columns=cols)


def eta_significance_p(groups, values) -> float:
    """One-way ANOVA F-test p-value for separation across ``groups``.

    ``groups`` are the (possibly string) group labels, ``values`` the numeric
    observations. Neutral p = 1 when there is nothing to test: fewer than two
    groups, no within-group degrees of freedom, or zero total variance.
    """
    g = np.asarray(groups)
    v = np.asarray(values, dtype=float)
    if g.shape != v.shape or v.size == 0:
        return 1.0
    finite = np.isfinite(v)
    g, v = g[finite], v[finite]
    labels = np.unique(g)
    k = len(labels)
    n = len(v)
    if k < 2 or n <= k:
        return 1.0
    grand = float(v.mean())
    ss_total = float(((v - grand) ** 2).sum())
    if ss_total <= 0:
        return 1.0
    ss_between = 0.0
    for lab in labels:
        m = g == lab
        ss_between += int(m.sum()) * (float(v[m].mean()) - grand) ** 2
    ss_within = ss_total - ss_between
    if ss_within <= 0:
        return 0.0 if ss_between > 0 else 1.0
    f_stat = (ss_between / (k - 1)) / (ss_within / (n - k))
    return float(sp_stats.f.sf(f_stat, k - 1, n - k))


def _pairwise_n(X: np.ndarray) -> np.ndarray:
    """Integer matrix of pairwise-complete observation counts for X."""
    k = X.shape[1]
    N = np.zeros((k, k), dtype=int)
    finite = np.isfinite(X)
    for i in range(k):
        for j in range(i, k):
            n = int((finite[:, i] & finite[:, j]).sum())
            N[i, j] = n
            N[j, i] = n
    return N


def _cluster_order(R: np.ndarray) -> list[int]:
    """Row/column order grouping correlated variables (average linkage).

    Distance = 1 - |r|; deterministic hierarchical clustering. Falls back to
    the given (spec) order when there is nothing to cluster (k < 2).
    """
    k = R.shape[0]
    if k < 2:
        return list(range(k))
    dist = 1.0 - np.abs(R)
    np.fill_diagonal(dist, 0.0)
    np.clip(dist, 0.0, None, out=dist)
    condensed = squareform(dist, checks=False)
    linkage = hierarchy.linkage(condensed, method="average")
    return [int(i) for i in hierarchy.leaves_list(linkage)]


def _predictor_matrix(spec: StudySpec, frame: pd.DataFrame) -> tuple[list[str], np.ndarray]:
    """Encoded correlatable-predictor matrix: ``(names, X)``.

    Same encoding the correlation view uses: spec order, unordered nominal
    categoricals excluded, ordinal levels encoded 0..k-1. Shared by the
    covariance table and the cluster-label computation so both see exactly
    the same matrix.
    """
    ordinal = _ordinal_indices(spec)
    pred_names = [
        p.name
        for p in spec.predictors
        if not (isinstance(p, CategoricalSpec) and not p.ordered)
    ]
    if not pred_names:
        return [], np.zeros((len(frame), 0))
    cols = []
    for name in pred_names:
        col = frame[name].to_numpy()
        if name in ordinal:
            col = np.array([ordinal[name][v] for v in col], dtype=float)
        else:
            col = col.astype(float)
        cols.append(col)
    return pred_names, np.column_stack(cols)


def cluster_labels(
    spec: StudySpec, frame: pd.DataFrame, threshold: float = 0.5
) -> dict[str, int]:
    """Cluster label per correlatable predictor (average linkage).

    Distance = 1 - |r| over the pairwise-complete correlation matrix;
    ``threshold`` cuts the dendrogram at that maximum cophenetic distance
    (Chris, 2026-12-16 — cluster-membership indication). Returns {} when
    fewer than two correlatable predictors exist.
    """
    names, X = _predictor_matrix(spec, frame)
    if len(names) < 2:
        return {}
    R = _pearson_matrix(X)
    dist = 1.0 - np.abs(R)
    np.fill_diagonal(dist, 0.0)
    np.clip(dist, 0.0, None, out=dist)
    condensed = squareform(dist, checks=False)
    linkage = hierarchy.linkage(condensed, method="average")
    labels = hierarchy.fcluster(linkage, t=float(threshold), criterion="distance")
    return {name: int(lab) for name, lab in zip(names, labels)}


def predictor_covariance_table(
    spec: StudySpec, frame: pd.DataFrame, cluster: bool = False
) -> pd.DataFrame:
    """Predictor x predictor correlation table with significance stars.

    Rows/columns = correlatable predictors in spec order (unordered nominal
    categoricals excluded — same convention as the correlation matrix view;
    ordinal levels encode 0..k-1). Cells are display strings (``+0.72***``).
    ``cluster=True`` reorders rows and columns together by average-linkage
    hierarchical clustering on distance 1 - |r|, grouping correlated blocks.
    """
    pred_names, X = _predictor_matrix(spec, frame)
    if not pred_names:
        return pd.DataFrame()
    R = _pearson_matrix(X)
    N = _pairwise_n(X)
    order = _cluster_order(R) if cluster else list(range(len(pred_names)))
    idx = [pred_names[o] for o in order]
    grid = [
        [
            format_corr_cell(R[oi, oj], significance_stars(significance_p(R[oi, oj], N[oi, oj])))
            for oj in order
        ]
        for oi in order
    ]
    return pd.DataFrame(grid, index=idx, columns=idx)


def response_response_table(spec: StudySpec, frame: pd.DataFrame) -> pd.DataFrame:
    """Response x response Pearson table with significance stars.

    Rows/columns = response display labels in spec order; cells are display
    strings (``+0.72***``). Failed-run NaN cells drop out pairwise per cell,
    so the table never poisons itself with missing data.
    """
    labels = [_response_label(rs) for rs in spec.responses]
    if not labels:
        return pd.DataFrame()
    cols = []
    for rs in spec.responses:
        if rs.name in frame.columns:
            cols.append(frame[rs.name].to_numpy(dtype=float))
        else:
            cols.append(np.full(len(frame), np.nan))
    X = np.column_stack(cols)
    R = _pearson_matrix(X)
    N = _pairwise_n(X)
    k = len(labels)
    grid = [
        [
            format_corr_cell(R[i, j], significance_stars(significance_p(R[i, j], N[i, j])))
            for j in range(k)
        ]
        for i in range(k)
    ]
    return pd.DataFrame(grid, index=labels, columns=labels)


def _dependence_cell(p, rs, frame: pd.DataFrame, ordinal: dict) -> str:
    """One cell of the predictor x response table (display string).

    Continuous/ordinal predictors get a signed Spearman rho cell; unordered
    categorical predictors get an unsigned correlation-ratio eta cell. Stars:
    t-test for rho, one-way ANOVA F-test for eta. Blank when the response
    column is missing or carries fewer than two finite values.
    """
    if rs.name not in frame.columns or p.name not in frame.columns:
        return ""
    target_all = frame[rs.name].to_numpy(dtype=float)
    keep = np.isfinite(target_all)
    if int(keep.sum()) < 2:
        return ""
    target = target_all[keep]
    raw = frame[p.name].to_numpy()[keep]
    if isinstance(p, CategoricalSpec) and not p.ordered:
        value = _correlation_ratio(raw, target)
        stars = significance_stars(eta_significance_p(raw, target))
        return format_corr_cell(value, stars, signed=False)
    if p.name in ordinal:
        index = ordinal[p.name]
        enc = np.array([index[v] for v in raw], dtype=float)
    else:
        enc = raw.astype(float)
    rho = pd.Series(enc).corr(pd.Series(target), method="spearman")
    value = 0.0 if not np.isfinite(rho) else float(rho)
    n = int((np.isfinite(enc) & np.isfinite(target)).sum())
    stars = significance_stars(significance_p(value, n))
    return format_corr_cell(value, stars, signed=True)


def predictor_response_table(spec: StudySpec, frame: pd.DataFrame) -> pd.DataFrame:
    """Predictor x response dependence table with significance stars.

    Rows = every predictor in spec order (unordered nominal categoricals
    included); columns = response display labels. Continuous/ordinal rows hold
    a signed Spearman rho cell (``+0.72***``); unordered categorical rows hold
    an unsigned correlation-ratio eta cell (``0.52``).
    """
    labels = [_response_label(rs) for rs in spec.responses]
    ordinal = _ordinal_indices(spec)
    rows = [p.name for p in spec.predictors]
    if not rows:
        return pd.DataFrame()
    grid = [
        [_dependence_cell(p, rs, frame, ordinal) for rs in spec.responses]
        for p in spec.predictors
    ]
    return pd.DataFrame(grid, index=rows, columns=labels)


def influence_facet_chart(spec: StudySpec, frame: pd.DataFrame) -> alt.Chart:
    """One faceted panel per response: signed dependence bars on predictors.

    Panel order = spec response order; titles carry the direction glyph
    (up/down/target/monitor, plus the formula marker). Bars sorted by
    |dependence| with the strongest on top; blue = positive, red = negative;
    shared x domain [-1.05, 1.05] across panels (approved Correlations-v2
    mockup 2). Responses with no dependence information render empty.
    """
    panels = []
    for rs in spec.responses:
        label = _response_label(rs)
        deps = input_dependence(spec, frame, rs.name)
        if deps:
            # input_dependence sorts |value| descending; reverse so the
            # strongest predictor sits on top of each panel's y-axis.
            rows = list(reversed(deps))
            df = pd.DataFrame(
                {
                    "predictor": [d.name for d in rows],
                    "value": [d.value for d in rows],
                    "metric": [d.metric for d in rows],
                    "rank": list(range(len(rows))),
                    "sign": [
                        "positive" if d.value > 0 else "negative" if d.value < 0 else "neutral"
                        for d in rows
                    ],
                }
            )
            bars = (
                alt.Chart(df)
                .mark_bar()
                .encode(
                    y=alt.Y(
                        "predictor:N",
                        sort=alt.SortField("rank", order="ascending"),
                        title=None,
                    ),
                    x=alt.X(
                        "value:Q",
                        scale=alt.Scale(domain=[-1.05, 1.05]),
                        title=None,
                    ),
                    color=alt.Color(
                        "sign:N",
                        scale=alt.Scale(
                            domain=["positive", "negative", "neutral"],
                            range=["#4C78A8", "#C82423", "#bbbbbb"],
                        ),
                        legend=None,
                    ),
                    tooltip=["predictor:N", "value:Q", "metric:N"],
                )
            )
            labels = (
                alt.Chart(df)
                .mark_text(fontSize=9, color="#333333")
                .encode(
                    x=alt.X(
                        "value:Q",
                        scale=alt.Scale(domain=[-1.05, 1.05]),
                    ),
                    y=alt.Y(
                        "predictor:N",
                        sort=alt.SortField("rank", order="ascending"),
                    ),
                    text=alt.Text("value:Q", format="+.2f"),
                )
            )
            chart = alt.layer(bars, labels).properties(
                width=_CHART_WIDTH, title=label, height=max(120, 26 * len(df))
            )
        else:
            chart = alt.Chart(pd.DataFrame({"v": []})).mark_text().properties(
                width=_CHART_WIDTH, title=label, height=60
            )
        panels.append(chart)
    if not panels:
        return alt.Chart(pd.DataFrame({"v": []})).mark_text()
    return alt.vconcat(*panels)


@dataclass(frozen=True)
class InteractionPair:
    """One predictor-pair entry of the interaction leaderboard."""

    pair: tuple[str, str]
    dr2: float


def _ols_r2(X: np.ndarray, y: np.ndarray) -> float:
    """R^2 of an OLS fit; X already includes the intercept column."""
    if y.size == 0:
        return 0.0
    ss_tot = float(((y - y.mean()) ** 2).sum())
    if ss_tot <= 0:
        return 0.0
    beta, _, _, _ = np.linalg.lstsq(X, y, rcond=None)
    resid = y - X @ beta
    ss_res = float((resid ** 2).sum())
    return max(0.0, 1.0 - ss_res / ss_tot)


def interaction_pairs(
    spec: StudySpec, frame: pd.DataFrame, response_name: str, k: int = 12
) -> list[InteractionPair]:
    """Predictor-pair interaction leaderboard ranked by delta-R^2.

    For every unordered pair of correlatable predictors (continuous + ordinal;
    unordered nominal categoricals are excluded — products of their encodings
    are not meaningful), delta-R^2 is the extra response variance explained by
    adding the x_i * x_j product term to a main-effects OLS model (intercept
    + every correlatable predictor). Rows with a non-finite response or a
    non-finite pair member drop out per pair; pairs without at least two
    complete rows score 0. Returns the top ``k`` pairs, ranked descending.
    """
    if response_name not in frame.columns or k <= 0:
        return []
    eligible = [
        p
        for p in spec.predictors
        if not (isinstance(p, CategoricalSpec) and not p.ordered)
    ]
    if len(eligible) < 2:
        return []
    ordinal = _ordinal_indices(spec)
    y_all = frame[response_name].to_numpy(dtype=float)
    enc: dict[str, np.ndarray] = {}
    for p in eligible:
        col = frame[p.name].to_numpy()
        if p.name in ordinal:
            enc[p.name] = np.array([ordinal[p.name][v] for v in col], dtype=float)
        else:
            enc[p.name] = col.astype(float)
    names = [p.name for p in eligible]
    results: list[InteractionPair] = []
    for a in range(len(names)):
        for b in range(a + 1, len(names)):
            na, nb = names[a], names[b]
            xa, xb = enc[na], enc[nb]
            mask = np.isfinite(y_all) & np.isfinite(xa) & np.isfinite(xb)
            n = int(mask.sum())
            if n < 2:
                results.append(InteractionPair((na, nb), 0.0))
                continue
            y = y_all[mask]
            base = [np.ones(n)] + [enc[nm][mask] for nm in names]
            X_main = np.column_stack(base)
            r2_main = _ols_r2(X_main, y)
            X_full = np.column_stack(base + [xa[mask] * xb[mask]])
            r2_full = _ols_r2(X_full, y)
            results.append(InteractionPair((na, nb), max(0.0, r2_full - r2_main)))
    results.sort(key=lambda r: -r.dr2)
    return results[:k]


def interaction_coherence(
    spec: StudySpec, frame: pd.DataFrame, k: int = 12
) -> CoherenceMap:
    """How consistently each interaction pair shows up across responses.

    coherence(pair) = fraction of responses whose top-``k`` interaction
    leaderboard contains that pair. A mechanism-like interaction (e.g.
    surfactant x temperature driving foam structure) tends to light up across
    related responses; an isolated spike in one response is the noise
    signature. The value does not depend on any selected response.

    Responses carrying no signal (constant or all-NaN column -> every
    delta-R^2 is 0) are excluded from the denominator, which the returned
    ``CoherenceMap`` exposes as ``n_responses`` (Chris, 2026-12-16).
    Returns an empty CoherenceMap when no response has signal or fewer than
    two correlatable predictors exist.
    """
    counts: dict[tuple[str, str], int] = {}
    denom = 0
    for r in spec.response_names:
        pairs = interaction_pairs(spec, frame, r, k=k)
        if not pairs or max(pr.dr2 for pr in pairs) <= 0.0:
            continue
        denom += 1
        for pr in pairs:
            counts[pr.pair] = counts.get(pr.pair, 0) + 1
    if denom == 0:
        return CoherenceMap(n_responses=0)
    return CoherenceMap({p: c / denom for p, c in counts.items()}, n_responses=denom)
