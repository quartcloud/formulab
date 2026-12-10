"""M5 visualization — correlation matrix math and headless figure rendering.

Everything here is headless and testable without a UI (Agg-safe); the
Streamlit layer (page layout, widgets, captions) lives in webapp.py.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass, field

import matplotlib
import matplotlib.figure
import numpy as np
import pandas as pd
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import RBF, ConstantKernel, WhiteKernel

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


_DIR_GLYPH = {"maximize": "↑", "minimize": "↓", "target": "◎"}


def response_profile_figure(
    spec: StudySpec,
    profiles: list[CandidateProfile],
    training: dict[str, np.ndarray],
    selected: str | None = None,
) -> matplotlib.figure.Figure:
    """Approved M5 mockup 3: candidate table + selected-candidate detail grid.

    ① Compact table — rows = candidates (run_id · kind · score labels),
    columns = responses (direction glyph + ƒ marker for formulas); each
    cell = training boxplot + predicted ± 95% CI + target band.
    ② Detail grid — one full panel per response for the selected candidate.

    Formula responses render as exact points (◆, no interval — Chris
    approved 2026-12-09). Empty ``profiles`` yields a blank figure;
    missing training/prediction entries degrade to empty cells.
    """
    fig = matplotlib.figure.Figure()
    responses = list(spec.responses)
    m = len(responses)
    if not profiles or m == 0:
        return fig

    n = len(profiles)
    sel = 0
    if selected is not None:
        for i, p in enumerate(profiles):
            if p.run_id == selected:
                sel = i
                break

    # per-response rendering info: (spec, glyph, is_formula, band)
    info = []
    for rs in responses:
        glyph = "◉" if rs.role == "monitor" else _DIR_GLYPH.get(rs.direction, "")
        band = None
        if rs.direction == "target" and rs.target is not None and rs.band is not None:
            band = (rs.target - rs.band, rs.target + rs.band)
        info.append((rs, glyph, rs.formula is not None, band))

    # shared xlim per response: training + predictions ± 95% CI + band, padded
    xlims = []
    for _rs, _g, _f, band in info:
        ext = []
        tr = np.asarray(training.get(_rs.name, np.array([])), dtype=float)
        tr = tr[np.isfinite(tr)]
        if len(tr):
            ext += [float(tr.min()), float(tr.max())]
        for p in profiles:
            ms = p.predicted.get(_rs.name)
            if ms is not None:
                ext += [ms[0] - 1.96 * ms[1], ms[0] + 1.96 * ms[1]]
        if band:
            ext += [band[0], band[1]]
        if not ext:
            ext = [0.0, 1.0]
        lo, hi = min(ext), max(ext)
        pad = (hi - lo) * 0.10 + 1e-9
        xlims.append((lo - pad, hi + pad))

    n_detail_cols = min(m, 5)
    n_detail_rows = math.ceil(m / n_detail_cols)
    fig = matplotlib.figure.Figure(
        figsize=(max(8.0, 2.2 + 1.6 * m), max(6.5, 2.6 + 1.05 * n + 1.35 * n_detail_rows))
    )
    gs = fig.add_gridspec(
        3 + n + n_detail_rows, 1 + m,
        height_ratios=[0.32, 0.26] + [1.0] * n + [0.26] + [1.25] * n_detail_rows,
        width_ratios=[2.1] + [1.0] * m,
        hspace=0.42, wspace=0.10, left=0.055, right=0.995, top=0.955, bottom=0.07,
    )

    def bare(ax):
        ax.set_xticks([])
        ax.set_yticks([])
        for s in ax.spines.values():
            s.set_visible(False)
        ax.set_facecolor("#FBFBFB")

    # column headers
    for j, (rs, glyph, is_formula, _band) in enumerate(info):
        ax = fig.add_subplot(gs[0, 1 + j])
        bare(ax)
        label = f"{rs.name} {glyph}" + ("  ƒ" if is_formula else "")
        ax.text(0.5, 0.5, label, transform=ax.transAxes, ha="center", va="center",
                fontsize=9, fontweight="bold",
                color="#B8860B" if is_formula else "#222222")

    # section header ①
    axs = fig.add_subplot(gs[1, :])
    axs.axis("off")
    axs.text(0.002, 0.5, "① candidate table — rows = candidates · columns = responses · "
             "cell = training boxplot + predicted ± CI + target band",
             transform=axs.transAxes, va="center", fontsize=10, fontweight="bold",
             color="#333333")

    # candidate rows
    for i, p in enumerate(profiles):
        lab = fig.add_subplot(gs[2 + i, 0])
        bare(lab)
        if i == sel:
            lab.set_facecolor("#FFF6E0")
        lab.set_xlim(0, 1)
        lab.set_ylim(0, 1)
        lab.text(0.02, 0.62, p.run_id, transform=lab.transAxes, fontsize=10,
                 fontweight="bold", va="center")
        tcol = "#2E8B57" if p.kind == "optimal" else "#D97B29"
        lab.text(0.02, 0.22, f"{p.kind} · score {p.score:.2f}"
                 + ("  ◀ selected" if i == sel else ""),
                 transform=lab.transAxes, fontsize=8, color=tcol, va="center")
        for j, (rs, _glyph, is_formula, band) in enumerate(info):
            ax = fig.add_subplot(gs[2 + i, 1 + j])
            bare(ax)
            ax.get_yaxis().set_visible(False)
            ax.set_xlim(*xlims[j])
            if band:
                ax.axvspan(*band, color="#2E8B57", alpha=0.14, zorder=0)
            tr = np.asarray(training.get(rs.name, np.array([])), dtype=float)
            tr = tr[np.isfinite(tr)]
            if len(tr):
                ax.boxplot([tr], orientation="horizontal", positions=[0], widths=0.42,
                           patch_artist=True,
                           boxprops={"facecolor": "#DCE9F5", "edgecolor": "#4C78A8", "lw": 0.7},
                           medianprops={"color": "#C82423", "lw": 1.2},
                           whiskerprops={"color": "#4C78A8", "lw": 0.7},
                           capprops={"color": "#4C78A8", "lw": 0.7},
                           flierprops={"marker": "o", "markersize": 2, "alpha": 0.45,
                                           "markerfacecolor": "#4C78A8"})
            ms = p.predicted.get(rs.name)
            if ms is not None:
                mean, std = ms
                if is_formula:
                    ax.plot([mean], [0], marker="D", color="#C82423",
                            markersize=5.5, zorder=6)
                else:
                    ax.errorbar([mean], [0], xerr=[[1.96 * std], [1.96 * std]],
                                fmt="none", ecolor="#C82423", elinewidth=1.4,
                                capsize=3.5, zorder=5)
                    ax.plot([mean], [0], marker="o", color="#C82423",
                            markersize=4.5, zorder=6)

    # section header ②
    axs = fig.add_subplot(gs[2 + n, :])
    axs.axis("off")
    axs.text(0.002, 0.5, f"② detail — {profiles[sel].run_id} (selected row): "
             "one panel per response",
             transform=axs.transAxes, va="center", fontsize=10, fontweight="bold",
             color="#333333")

    # detail grid
    gsd = gs[3 + n:, :].subgridspec(n_detail_rows, n_detail_cols,
                                      wspace=0.30, hspace=0.55)
    for j, (rs, glyph, is_formula, band) in enumerate(info):
        ax = fig.add_subplot(gsd[j // n_detail_cols, j % n_detail_cols])
        lo, hi = xlims[j]
        ax.set_xlim(lo, hi)
        if band:
            ax.axvspan(*band, color="#2E8B57", alpha=0.14, zorder=0)
        tr = np.asarray(training.get(rs.name, np.array([])), dtype=float)
        tr = tr[np.isfinite(tr)]
        if len(tr):
            ax.boxplot([tr], orientation="horizontal", positions=[0.30], widths=0.20,
                       patch_artist=True,
                       boxprops={"facecolor": "#DCE9F5", "edgecolor": "#4C78A8"},
                       medianprops={"color": "#C82423", "lw": 1.5},
                       whiskerprops={"color": "#4C78A8"},
                       capprops={"color": "#4C78A8"},
                       flierprops={"marker": "o", "markersize": 2.5, "alpha": 0.5,
                                       "markerfacecolor": "#4C78A8"})
        ms = profiles[sel].predicted.get(rs.name)
        if ms is not None:
            mean, std = ms
            if is_formula:
                ax.plot([mean], [0.74], marker="D", color="#C82423",
                        markersize=6.5, zorder=6)
                ax.annotate("exact (formula)", xy=(mean, 0.74),
                            xytext=(0.02, 0.50), textcoords=ax.transAxes,
                            ha="left", fontsize=6.5, color="#C82423",
                            arrowprops={"arrowstyle": "->", "color": "#C82423", "lw": 0.8})
            else:
                ax.errorbar([mean], [0.74], xerr=[[1.96 * std], [1.96 * std]],
                            fmt="none", ecolor="#C82423", elinewidth=1.8,
                            capsize=4.5, zorder=5)
                ax.plot([mean], [0.74], marker="o", color="#C82423",
                        markersize=5.5, zorder=6)
        ax.set_yticks([0.30, 0.74])
        ax.set_yticklabels(["train", "pred"], fontsize=6.5)
        ax.set_title(f"{rs.name} {glyph}" + ("  ƒ" if is_formula else ""),
                     fontsize=8.5, fontweight="bold",
                     color="#B8860B" if is_formula else "#222222")
        ax.tick_params(labelsize=6.5)
        ax.grid(axis="x", alpha=0.25)

    fig.text(0.5, 0.012,
             "cell encoding: blue box = training distribution · red ● / ◆ = predicted · "
             "—|— = 95% CI (formula = exact, no interval) · green band = target · ƒ = formula",
             ha="center", fontsize=8, style="italic", color="#555555")
    return fig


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
