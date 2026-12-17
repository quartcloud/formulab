"""M5 visualization math — correlation matrix view (TDD cycles).

Pure computation lives in formulab.viz; rendering lives in webapp.py.
"""

from __future__ import annotations

import math

import matplotlib

matplotlib.use("Agg")

import matplotlib.figure
import numpy as np
import pandas as pd
import pytest

from formulab.spec import spec_from_dict
from formulab.viz import (
    _CHART_WIDTH,
    CandidateProfile,
    _response_label,
    all_candidate_profiles,
    ard_relevance_frame,
    band_cell_css,
    candidate_profiles,
    cluster_labels,
    coherence_band,
    coherence_cell_css,
    corr_cell_css,
    correlation_figure,
    correlation_matrix,
    eta_significance_p,
    format_corr_cell,
    influence_facet_chart,
    input_dependence,
    interaction_coherence,
    interaction_figure,
    interaction_pairs,
    model_performance_frame,
    pareto_connects_front,
    pareto_figure,
    pareto_front_indices,
    predictor_covariance_table,
    predictor_response_table,
    profile_summary_frame,
    response_profile_chart,
    response_response_table,
    sensitivity_figure,
    significance_p,
    significance_stars,
    training_by_response,
)


def test_correlation_matrix_pearson_values_for_continuous_predictors_and_responses():
    spec = spec_from_dict(
        {
            "name": "cont_demo",
            "predictors": [
                {"name": "x1", "min": 0.0, "max": 10.0},
                {"name": "x2", "min": 0.0, "max": 5.0},
            ],
            "responses": [{"name": "y", "direction": "maximize"}],
        }
    )
    frame = pd.DataFrame(
        {
            "x1": [1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
            "x2": [6.0, 5.0, 4.0, 3.0, 2.0, 1.0],
            "y": [2.0, 4.0, 6.0, 8.0, 10.0, 12.0],
        }
    )
    names, R = correlation_matrix(spec, frame)
    assert names == ["x1", "x2", "y"]
    assert np.allclose(
        R,
        [
            [1.0, -1.0, 1.0],
            [-1.0, 1.0, -1.0],
            [1.0, -1.0, 1.0],
        ],
    )


def test_correlation_matrix_constant_column_is_neutral():
    spec = spec_from_dict(
        {
            "name": "const_demo",
            "predictors": [
                {"name": "x1", "min": 0.0, "max": 10.0},
                {"name": "x2", "min": 0.0, "max": 5.0},
            ],
            "responses": [{"name": "y", "direction": "maximize"}],
        }
    )
    frame = pd.DataFrame(
        {
            "x1": [1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
            "x2": [3.0] * 6,  # constant: never varied in the lab
            "y": [2.0, 4.0, 6.0, 8.0, 10.0, 12.0],
        }
    )
    names, R = correlation_matrix(spec, frame)
    assert names == ["x1", "x2", "y"]
    assert np.all(np.isfinite(R))
    # a constant column correlates with nothing: its whole row/column is neutral 0
    assert np.allclose(R[1], [0.0, 0.0, 0.0])
    assert np.allclose(R[0, 2], 1.0)


def test_correlation_matrix_treats_nan_pairwise():
    spec = spec_from_dict(
        {
            "name": "nan_demo",
            "predictors": [
                {"name": "x1", "min": 0.0, "max": 10.0},
                {"name": "x2", "min": 0.0, "max": 10.0},
            ],
            "responses": [{"name": "y", "direction": "maximize"}],
        }
    )
    frame = pd.DataFrame(
        {
            "x1": [1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
            "x2": [2.0, 1.0, 4.0, 3.0, 6.0, 5.0],
            "y": [np.nan, 4.0, 6.0, 8.0, 10.0, 12.0],  # failed run -> NaN response
        }
    )
    _names, R = correlation_matrix(spec, frame)
    assert np.all(np.isfinite(R))
    # x1/x2 have no NaN: r uses all 6 rows = 14.5/17.5 (hand-verified)
    assert np.isclose(R[0, 1], 14.5 / 17.5)
    # x2/y share only the 5 finite-y rows: r = 20/sqrt(592) (hand-verified);
    # listwise deletion would give 0.8220 instead — this pins pairwise semantics
    assert np.isclose(R[1, 2], 20 / np.sqrt(592))
    assert not np.isclose(R[0, 1], R[1, 2])


def test_correlation_matrix_degenerate_frames_are_all_zero():
    spec = spec_from_dict(
        {
            "name": "degenerate_demo",
            "predictors": [
                {"name": "x1", "min": 0.0, "max": 10.0},
                {"name": "x2", "min": 0.0, "max": 10.0},
            ],
            "responses": [{"name": "y", "direction": "maximize"}],
        }
    )
    # empty frame: no runs yet
    empty = pd.DataFrame(
        {"x1": pd.Series(dtype=float), "x2": pd.Series(dtype=float), "y": pd.Series(dtype=float)}
    )
    _names, R = correlation_matrix(spec, empty)
    assert np.all(R == 0.0)
    # single row: no variance information at all
    one = pd.DataFrame({"x1": [1.0], "x2": [2.0], "y": [3.0]})
    _names, R = correlation_matrix(spec, one)
    assert np.all(R == 0.0)
    # all-NaN response column: that variable is neutral, others still correlate
    nan_col = pd.DataFrame(
        {
            "x1": [1.0, 2.0, 3.0, 4.0],
            "x2": [4.0, 3.0, 2.0, 1.0],
            "y": [np.nan] * 4,
        }
    )
    _names, R = correlation_matrix(spec, nan_col)
    assert np.all(np.isfinite(R))
    assert np.allclose(R[2], [0.0, 0.0, 0.0])
    assert np.isclose(R[0, 1], -1.0)


def test_correlation_matrix_encodes_ordinal_categoricals_as_level_indices():
    spec = spec_from_dict(
        {
            "name": "ord_demo",
            "predictors": [
                {"name": "x1", "min": 0.0, "max": 10.0},
                {"name": "grade", "levels": ["low", "med", "high"], "ordered": True},
            ],
            "responses": [{"name": "y", "direction": "maximize"}],
        }
    )
    frame = pd.DataFrame(
        {
            "x1": [1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
            "grade": ["low", "med", "high", "low", "med", "high"],
            "y": [2.0, 4.0, 6.0, 8.0, 10.0, 12.0],
        }
    )
    names, R = correlation_matrix(spec, frame)
    assert names == ["x1", "grade", "y"]
    # grade encodes to [0,1,2,0,1,2]: r with x1=[1..6] is 0.478091... (hand-verified)
    assert np.allclose(R, [[1.0, 0.478091, 1.0],
                           [0.478091, 1.0, 0.478091],
                           [1.0, 0.478091, 1.0]], atol=1e-5)


def test_correlation_matrix_excludes_unordered_categorical_predictors():
    spec = spec_from_dict(
        {
            "name": "cat_demo",
            "predictors": [
                {"name": "x1", "min": 0.0, "max": 10.0},
                {"name": "x2", "min": 0.0, "max": 5.0},
                {"name": "supplier", "levels": ["a", "b", "c"]},
            ],
            "responses": [{"name": "y", "direction": "maximize"}],
        }
    )
    frame = pd.DataFrame(
        {
            "x1": [1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
            "x2": [6.0, 5.0, 4.0, 3.0, 2.0, 1.0],
            "supplier": ["a", "b", "c", "a", "b", "c"],
            "y": [2.0, 4.0, 6.0, 8.0, 10.0, 12.0],
        }
    )
    names, R = correlation_matrix(spec, frame)
    assert names == ["x1", "x2", "y"]
    assert np.allclose(
        R,
        [
            [1.0, -1.0, 1.0],
            [-1.0, 1.0, -1.0],
            [1.0, -1.0, 1.0],
        ],
    )


def _fig_spec():
    return spec_from_dict(
        {
            "name": "fig_demo",
            "predictors": [
                {"name": "x1", "min": 0.0, "max": 10.0},
                {"name": "x2", "min": 0.0, "max": 5.0},
            ],
            "responses": [{"name": "y", "direction": "maximize"}],
        }
    )


def test_correlation_figure_is_an_nx_n_grid_of_axes():
    frame = pd.DataFrame(
        {
            "x1": [1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
            "x2": [6.0, 5.0, 4.0, 3.0, 2.0, 1.0],
            "y": [2.0, 4.0, 6.0, 8.0, 10.0, 12.0],
        }
    )
    fig = correlation_figure(_fig_spec(), frame)
    assert isinstance(fig, matplotlib.figure.Figure)
    assert len(fig.axes) == 9  # 3 variables -> 3x3 grid


def test_correlation_figure_survives_degenerate_columns():
    # empty frame and an all-NaN response column must not raise
    empty = pd.DataFrame(
        {"x1": pd.Series(dtype=float), "x2": pd.Series(dtype=float), "y": pd.Series(dtype=float)}
    )
    fig = correlation_figure(_fig_spec(), empty)
    assert len(fig.axes) == 9
    nan_col = pd.DataFrame(
        {"x1": [1.0, 2.0, 3.0, 4.0], "x2": [4.0, 3.0, 2.0, 1.0], "y": [np.nan] * 4}
    )
    fig = correlation_figure(_fig_spec(), nan_col)
    assert len(fig.axes) == 9


def test_correlation_figure_size_is_capped_for_wide_studies():
    # Chris 2026-12-10: unbounded figsize (2.2in per variable) blew past
    # Streamlit's websocket message limit on wide studies -> the figure must
    # stay bounded no matter how many variables the spec has.
    n_pred, n_resp = 30, 6
    predictors = [{"name": f"x{i}", "min": 0.0, "max": 1.0} for i in range(n_pred)]
    responses = [{"name": f"y{i}", "direction": "maximize"} for i in range(n_resp)]
    spec = spec_from_dict({"name": "wide", "predictors": predictors, "responses": responses})
    cols = [f"x{i}" for i in range(n_pred)] + [f"y{i}" for i in range(n_resp)]
    rng = np.random.default_rng(0)
    frame = pd.DataFrame(rng.normal(size=(25, len(cols))), columns=cols)
    fig = correlation_figure(spec, frame)
    w, h = fig.get_size_inches()
    assert w <= 16.0
    assert h <= 16.0


# --------------------------------------------------------------------------
# response-profile view: candidate extraction from iteration records
# --------------------------------------------------------------------------


def _records(*batches):
    """Iteration records as the store writes them (one dict per batch)."""
    return [
        {
            "iteration": i + 1,
            "candidates": [
                {
                    "run_id": rid,
                    "kind": kind,
                    "score": score,
                    "values": {"x1": 1.0},
                    "predicted": {r: [m, s] for r, (m, s) in predicted.items()},
                }
                for rid, kind, score, predicted in batch
            ],
        }
        for i, batch in enumerate(batches)
    ]


def test_candidate_profiles_takes_the_latest_batch():
    records = _records(
        [("c1", "optimal", 0.9, {"y": (2.0, 0.0)}), ("c2", "exploratory", 0.1, {"y": (1.0, 0.5)})],
        [("c3", "optimal", 0.8, {"y": (3.0, 0.0)})],
    )
    profiles = candidate_profiles(records)
    assert [p.run_id for p in profiles] == ["c3"]
    assert profiles[0].kind == "optimal"
    assert profiles[0].score == 0.8
    assert profiles[0].predicted == {"y": (3.0, 0.0)}
    # generation = the iteration number of the record it came from (2026-12-16)
    assert profiles[0].generation == 2


def test_candidate_profiles_empty_without_iterations():
    assert candidate_profiles([]) == []


def test_all_candidate_profiles_flattens_every_generation():
    records = _records(
        [("c1", "optimal", 0.9, {"y": (2.0, 0.0)}), ("c2", "exploratory", 0.1, {"y": (1.0, 0.5)})],
        [("c3", "optimal", 0.8, {"y": (3.0, 0.0)})],
        [],
    )
    profiles = all_candidate_profiles(records)
    # oldest generation first; empty batches contribute nothing
    assert [(p.run_id, p.generation) for p in profiles] == [
        ("c1", 1),
        ("c2", 1),
        ("c3", 2),
    ]


def test_all_candidate_profiles_empty_without_iterations():
    assert all_candidate_profiles([]) == []


def test_all_candidate_profiles_tags_legacy_records_generation_zero():
    records = [{"candidates": [{"run_id": "c1", "kind": "optimal", "score": 0.5, "predicted": {}}]}]
    profiles = all_candidate_profiles(records)
    assert profiles[0].generation == 0


def test_candidate_profile_is_frozen():
    p = CandidateProfile(run_id="c1", kind="optimal", score=0.5, predicted={})
    with pytest.raises(AttributeError):
        p.run_id = "other"  # type: ignore[misc]


def test_training_by_response_collects_finite_values_per_response():
    from formulab.dataset import Run

    runs = (
        Run(run_id="r1", values={}, responses={"y": 1.0, "z": None}, status="completed"),
        Run(run_id="r2", values={}, responses={"y": None, "z": 4.0}, status="failed"),
        Run(run_id="r3", values={}, responses={"y": 3.0, "z": 5.0}, status="completed"),
    )
    out = training_by_response(runs)
    assert sorted(out) == ["y", "z"]
    assert np.allclose(out["y"], [1.0, 3.0])  # None dropped, order preserved
    assert np.allclose(out["z"], [4.0, 5.0])


def test_training_by_response_empty_without_runs():
    assert training_by_response(()) == {}


# --------------------------------------------------------------------------
# response-profile view: figure builders (approved mockup 3 layout)
# --------------------------------------------------------------------------


def _profile_spec():
    """3 responses: maximize (gp), target+band (gp), formula (exact)."""
    return spec_from_dict(
        {
            "name": "prof_demo",
            "predictors": [{"name": "x1", "min": 0.0, "max": 10.0}],
            "responses": [
                {"name": "yield", "direction": "maximize"},
                {"name": "purity", "direction": "target", "target": 95.0, "band": 2.0},
                {"name": "cost", "direction": "minimize", "formula": "x1 * 2"},
            ],
        }
    )


def _profiles():
    return [
        CandidateProfile(
            run_id="c1", kind="optimal", score=0.9, generation=1,
            predicted={"yield": (50.0, 2.0), "purity": (94.0, 1.5), "cost": (7.0, 0.0)},
        ),
        CandidateProfile(
            run_id="c2", kind="exploratory", score=0.4, generation=2,
            predicted={"yield": (30.0, 3.0), "purity": (90.0, 2.0), "cost": (9.0, 0.0)},
        ),
    ]


def _training():
    rng = np.random.default_rng(7)
    return {name: rng.normal(50, 5, 12) for name in ("yield", "purity", "cost")}


def test_profile_summary_frame_columns_and_values():
    frame = profile_summary_frame(_profiles(), _profile_spec())
    assert list(frame.columns) == ["generation", "run_id", "kind", "score",
                                    "yield ↑", "purity ◎", "cost ↓ ƒ"]
    assert frame["generation"].tolist() == [1, 2]
    assert frame["run_id"].tolist() == ["c1", "c2"]
    assert frame["kind"].tolist() == ["optimal", "exploratory"]
    assert frame["yield ↑"].tolist() == [50.0, 30.0]
    assert frame["cost ↓ ƒ"].tolist() == [7.0, 9.0]


def test_profile_summary_frame_empty_profiles_has_columns():
    frame = profile_summary_frame([], _profile_spec())
    assert len(frame) == 0
    assert list(frame.columns) == ["generation", "run_id", "kind", "score",
                                    "yield ↑", "purity ◎", "cost ↓ ƒ"]


def test_profile_summary_frame_missing_prediction_is_nan():
    profiles = [CandidateProfile(run_id="c1", kind="optimal", score=0.5,
                                 predicted={"yield": (50.0, 2.0)})]
    frame = profile_summary_frame(profiles, _profile_spec())
    assert frame["yield ↑"].iloc[0] == 50.0
    assert np.isnan(frame["purity ◎"].iloc[0])
    assert np.isnan(frame["cost ↓ ƒ"].iloc[0])


def _strip_marks(strip: dict) -> list[str]:
    """Mark types of a strip's layers, in layer order."""
    marks = []
    for layer in strip["layer"]:
        mark = layer["mark"]
        marks.append(mark if isinstance(mark, str) else mark["type"])
    return marks


def _rows_of(chart_dict: dict, data: dict | None) -> list[dict]:
    """Resolve an altair data reference (inline values or named dataset)."""
    if data is None:
        raise AssertionError("layer has no data")
    if "values" in data:
        return data["values"]
    return chart_dict["datasets"][data["name"]]


def _strip_rows(chart_dict: dict, strip: dict, mark_type: str) -> list[dict]:
    """Data rows backing the first layer of ``mark_type`` in a strip.

    altair's serialization shape varies: private per-layer data is inlined as
    ``{"values": [...]}``, shared data is extracted into top-level ``datasets``
    keyed by name, and single-layer strips hoist the data to the strip level.
    """
    for layer in strip["layer"]:
        mark = layer["mark"]
        mtype = mark if isinstance(mark, str) else mark["type"]
        if mtype == mark_type:
            return _rows_of(chart_dict, layer.get("data") or strip.get("data"))
    raise AssertionError(f"no {mark_type!r} layer in strip")


def test_response_profile_chart_vconcat_with_independent_scales():
    chart = response_profile_chart(_profile_spec(), _profiles()[0], _training())
    spec = chart.to_dict()
    assert spec["resolve"] == {"scale": {"x": "independent", "y": "independent"}}
    assert len(spec["vconcat"]) == 3


def test_response_profile_chart_strips_follow_spec_order_with_glyph_labels():
    chart = response_profile_chart(_profile_spec(), _profiles()[0], _training())
    spec = chart.to_dict()
    labels = [_strip_rows(spec, strip, "boxplot")[0]["g"] for strip in spec["vconcat"]]
    assert labels == ["yield ↑", "purity ◎", "cost ↓ ƒ"]


def test_response_profile_chart_maximize_strip_box_point_ci():
    chart = response_profile_chart(_profile_spec(), _profiles()[0], _training())
    spec = chart.to_dict()
    strip = spec["vconcat"][0]
    # Chris 2026-12-16: whisker caps, hover overlay, CI, predicted point on top
    assert _strip_marks(strip) == ["boxplot", "tick", "rect", "rule", "point"]
    # CI rule data: mean ± 1.96σ (yield: 50.0, 2.0)
    ci_rows = _strip_rows(spec, strip, "rule")
    assert ci_rows[0]["lo"] == pytest.approx(50.0 - 1.96 * 2.0)
    assert ci_rows[0]["hi"] == pytest.approx(50.0 + 1.96 * 2.0)
    pt_rows = _strip_rows(spec, strip, "point")
    assert pt_rows[0]["mean"] == 50.0


def test_response_profile_chart_formula_strip_has_no_ci_rule():
    chart = response_profile_chart(_profile_spec(), _profiles()[0], _training())
    spec = chart.to_dict()
    strip = spec["vconcat"][2]  # cost ↓ ƒ — formula, std 0
    assert _strip_marks(strip) == ["boxplot", "tick", "rect", "point"]


def test_response_profile_chart_target_strip_band_center_point_and_z_order():
    chart = response_profile_chart(_profile_spec(), _profiles()[0], _training())
    spec = chart.to_dict()
    strip = spec["vconcat"][1]
    # Chris 2026-12-16 (round 3): band at the bottom; ALL points are the last
    # layer (target centre then predicted) so the CI rule can never overlap
    # them and block their hover tooltips.
    assert _strip_marks(strip) == ["rect", "boxplot", "tick", "rect", "rule", "point", "point"]
    rect_rows = [
        row
        for layer in strip["layer"]
        if (layer["mark"] if isinstance(layer["mark"], str) else layer["mark"]["type"]) == "rect"
        for row in _rows_of(spec, layer.get("data") or strip.get("data"))
    ]
    band = next(r for r in rect_rows if "lo" in r)
    assert band["lo"] == 93.0
    assert band["hi"] == 97.0


def test_response_profile_chart_point_tracks_selected_profile():
    chart = response_profile_chart(_profile_spec(), _profiles()[1], _training())
    spec = chart.to_dict()
    pt_rows = _strip_rows(spec, spec["vconcat"][0], "point")
    assert pt_rows[0]["mean"] == 30.0  # c2: yield (30.0, 3.0)


def test_response_profile_chart_renders_with_no_training_or_predictions():
    profile = CandidateProfile(run_id="c1", kind="optimal", score=0.5, predicted={})
    training = {"yield": np.array([1.0, np.nan])}
    chart = response_profile_chart(_profile_spec(), profile, training)
    spec = chart.to_dict()
    assert len(spec["vconcat"]) == 3
    rows = _strip_rows(spec, spec["vconcat"][0], "boxplot")
    assert len(rows) == 1  # NaN dropped


def test_response_profile_chart_responses_subset_draws_only_those_strips():
    # Chris 2026-12-17: two-column layout — the webapp draws the responses in
    # two halves; each half is its own vconcat composition.
    spec = _profile_spec()
    chart = response_profile_chart(
        spec, _profiles()[0], _training(), responses=spec.responses[1:2]
    )
    d = chart.to_dict()
    assert len(d["vconcat"]) == 1
    labels = [_strip_rows(d, s, "boxplot")[0]["g"] for s in d["vconcat"]]
    assert labels == ["purity ◎"]


def test_response_profile_chart_responses_subset_follows_given_order():
    spec = _profile_spec()
    chart = response_profile_chart(
        spec, _profiles()[0], _training(),
        responses=[spec.responses[2], spec.responses[0]],
    )
    d = chart.to_dict()
    assert len(d["vconcat"]) == 2
    labels = [_strip_rows(d, s, "boxplot")[0]["g"] for s in d["vconcat"]]
    assert labels == ["cost ↓ ƒ", "yield ↑"]


def test_response_profile_chart_width_parameter_bounds_strips():
    # Two-column charts need a narrower plot width than the full-width default.
    chart = response_profile_chart(
        _profile_spec(), _profiles()[0], _training(), width=420
    )
    d = chart.to_dict()
    # properties(width=...) lands on each strip chart (the vconcat child)
    widths = {s.get("width") for s in d["vconcat"]}
    assert widths == {420}
    # ...and the default stays at the bounded full-width value
    d_default = response_profile_chart(_profile_spec(), _profiles()[0], _training()).to_dict()
    assert {s.get("width") for s in d_default["vconcat"]} == {700}


def test_response_profile_chart_responsive_mode_uses_fit_x_autosize():
    # Chris 2026-12-17: the two side-by-side column charts must sum to the
    # same width as the stretch dataframe above them. width=None switches to
    # responsive mode: strips carry no fixed width and the composition gets a
    # top-level autosize fit-x, so the total SVG width matches the container.
    chart = response_profile_chart(
        _profile_spec(), _profiles()[0], _training(), width=None
    )
    d = chart.to_dict()
    assert d.get("autosize") == {"type": "fit-x", "contains": "padding"}
    # strips omit width entirely — passing None would fail altair schema
    # validation ("None is not of type 'number'")
    assert all("width" not in strip for strip in d["vconcat"])
    # the bounded default mode carries no top-level autosize and keeps explicit
    # strip widths
    d_default = response_profile_chart(
        _profile_spec(), _profiles()[0], _training()
    ).to_dict()
    assert "autosize" not in d_default
    assert all("width" in strip for strip in d_default["vconcat"])


def _monitor_spec():
    return spec_from_dict(
        {
            "name": "mon_demo",
            "predictors": [{"name": "x1", "min": 0.0, "max": 10.0}],
            "responses": [
                {"name": "watch", "direction": "maximize", "role": "monitor"},
                {"name": "purity", "direction": "target", "target": 95.0, "band": 2.0},
            ],
        }
    )


def test_monitor_glyph_is_distinct_from_target_glyph():
    # Chris 2026-12-11: monitor ◉ and target ◎ were near-identical circles
    # at render size — the monitor marker must be a distinct shape family.
    frame = profile_summary_frame(
        [CandidateProfile(run_id="c1", kind="optimal", score=0.5,
                          predicted={"watch": (1.0, 0.0), "purity": (95.0, 0.0)})],
        _monitor_spec(),
    )
    assert "watch ◇" in frame.columns
    assert "purity ◎" in frame.columns


def test_response_profile_chart_palette_is_bright_for_dark_mode():
    # Chris 2026-12-11: the muted palette was dull in Streamlit dark mode.
    chart = response_profile_chart(_profile_spec(), _profiles()[0], _training())
    spec = chart.to_dict()
    pairs = []
    for strip in spec["vconcat"]:
        for layer in strip["layer"]:
            mark = layer["mark"]
            if isinstance(mark, dict) and "color" in mark:
                pairs.append((mark["type"], mark["color"]))
    assert ("boxplot", "#64B5F6") in pairs
    assert ("point", "#FF5252") in pairs
    assert ("rect", "#4ADE80") in pairs
    assert ("rule", "#FF5252") in pairs  # CI rule
    assert ("point", "#4ADE80") in pairs  # target centre point (Chris 2026-12-16: was a rule)


def test_response_profile_chart_spacing_separates_panels():
    # Chris 2026-12-11: panels sat 6px apart — axis labels bled into the
    # chart below; the stack needs real breathing room.
    chart = response_profile_chart(_profile_spec(), _profiles()[0], _training())
    assert chart.to_dict()["spacing"] == 30


def test_response_profile_chart_strips_have_bounded_explicit_width():
    # Chris 2026-12-17 feedback: the response charts made the main area
    # horizontally scrollable. vconcat-of-layers is a nested composition;
    # under width="stretch" the frontend forces the plot area to container
    # width and vega adds axis decorations on top -> total SVG exceeds the
    # container. Explicit bounded widths keep every strip narrower than the
    # main area, so no horizontal scroll is ever needed.
    chart = response_profile_chart(_profile_spec(), _profiles()[0], _training())
    spec = chart.to_dict()
    widths = [strip.get("width") for strip in spec["vconcat"]]
    assert widths and all(w is not None for w in widths), "strips need explicit width"
    assert all(w == _CHART_WIDTH for w in widths)
    assert 0 < _CHART_WIDTH <= 900  # bounded: fits any main area


def test_response_profile_chart_y_axis_labels_are_large():
    # Chris 2026-12-11: the goal glyphs on the response labels were tiny.
    chart = response_profile_chart(_profile_spec(), _profiles()[0], _training())
    spec = chart.to_dict()
    for strip in spec["vconcat"]:
        for layer in strip["layer"]:
            y = layer.get("encoding", {}).get("y", {})
            assert y.get("axis", {}).get("labelFontSize") == 16


def test_response_profile_chart_boxplot_tooltip_names_the_response():
    # Chris 2026-12-11: training boxplot tooltips read "Max of null" /
    # "Q1 of null" — they must name the response and its set.
    chart = response_profile_chart(_profile_spec(), _profiles()[0], _training())
    spec = chart.to_dict()
    strip = spec["vconcat"][0]  # yield ↑
    box_layer = next(
        layer for layer in strip["layer"]
        if (layer["mark"] if isinstance(layer["mark"], str) else layer["mark"]["type"]) == "boxplot"
    )
    titles = [t["title"] for t in box_layer["encoding"]["tooltip"]]
    assert titles == [
        "Max of yield ↑ (training set)",
        "Q3 of yield ↑ (training set)",
        "Median of yield ↑ (training set)",
        "Q1 of yield ↑ (training set)",
        "Min of yield ↑ (training set)",
    ]


def test_response_profile_chart_ci_rule_tooltip_shows_prediction_value():
    # Chris 2026-12-11: hovering the red point/bar showed raw lo/hi fields
    # and the response name where the predicted value belongs.
    chart = response_profile_chart(_profile_spec(), _profiles()[0], _training())
    spec = chart.to_dict()
    strip = spec["vconcat"][0]  # yield ↑
    rule_layer = next(
        layer for layer in strip["layer"]
        if (layer["mark"] if isinstance(layer["mark"], str) else layer["mark"]["type"]) == "rule"
        and "tooltip" in layer.get("encoding", {})
    )
    titles = [t["title"] for t in rule_layer["encoding"]["tooltip"]]
    assert titles == [
        "predicted mean of yield ↑",
        "95% CI low of yield ↑",
        "95% CI high of yield ↑",
    ]
    rows = _strip_rows(spec, strip, "rule")
    assert rows[0]["mean"] == pytest.approx(50.0)


def test_response_profile_chart_target_marks_have_named_tooltips():
    chart = response_profile_chart(_profile_spec(), _profiles()[0], _training())
    spec = chart.to_dict()
    strip = spec["vconcat"][1]  # purity ◎ target 95 band 2
    rect_layer = next(
        layer for layer in strip["layer"]
        if (layer["mark"] if isinstance(layer["mark"], str) else layer["mark"]["type"]) == "rect"
        and layer["mark"].get("color") == "#4ADE80"  # the target band, not the hover overlay
    )
    assert [t["title"] for t in rect_layer["encoding"]["tooltip"]] == [
        "band low of purity ◎",
        "band high of purity ◎",
    ]
    target_point = next(
        (
            layer for layer in strip["layer"]
            if (layer["mark"] if isinstance(layer["mark"], str) else layer["mark"]["type"]) == "point"
            and "tooltip" in layer.get("encoding", {})
            and [t["title"] for t in layer["encoding"]["tooltip"]] == ["target of purity ◎"]
        ),
        None,
    )
    assert target_point is not None


def test_response_profile_chart_whisker_caps_at_tukey_whisker_ends():
    # Chris 2026-12-16: caps make the whisker ends easy to find.
    chart = response_profile_chart(_profile_spec(), _profiles()[0], _training())
    spec = chart.to_dict()
    strip = spec["vconcat"][0]
    assert "tick" in _strip_marks(strip)
    rows = _strip_rows(spec, strip, "tick")
    assert len(rows) == 2
    # Tukey whisker ends: most extreme values within 1.5·IQR of the quartiles
    tr = _training()["yield"]
    q1, q3 = np.percentile(tr, [25, 75])
    iqr = q3 - q1
    lo_end = float(tr[tr >= q1 - 1.5 * iqr].min())
    hi_end = float(tr[tr <= q3 + 1.5 * iqr].max())
    assert sorted(r["w"] for r in rows) == pytest.approx([lo_end, hi_end])


def test_response_profile_chart_boxplot_size_widens_training_box():
    # Chris 2026-12-16: widen the training box (default ≈14 px).
    chart = response_profile_chart(_profile_spec(), _profiles()[0], _training())
    spec = chart.to_dict()
    strip = spec["vconcat"][0]
    box = next(
        layer for layer in strip["layer"]
        if (layer["mark"] if isinstance(layer["mark"], str) else layer["mark"]["type"]) == "boxplot"
    )
    assert box["mark"]["size"] == 28


def test_response_profile_chart_points_are_fully_opaque():
    # Chris 2026-12-16: transparency 0 on the points.
    chart = response_profile_chart(_profile_spec(), _profiles()[0], _training())
    spec = chart.to_dict()
    points = 0
    for strip in spec["vconcat"]:
        for layer in strip["layer"]:
            mark = layer["mark"] if isinstance(layer["mark"], dict) else {"type": layer["mark"]}
            if mark["type"] == "point":
                assert mark.get("opacity") == 1
                points += 1
    assert points == 4  # yield + purity (target centre + predicted) + cost


def test_response_profile_chart_ci_rule_is_bold():
    # Chris 2026-12-16: prediction interval ~10% transparency => opacity 0.9.
    chart = response_profile_chart(_profile_spec(), _profiles()[0], _training())
    spec = chart.to_dict()
    strip = spec["vconcat"][0]  # yield: CI present (std 2.0)
    rules = [
        layer for layer in strip["layer"]
        if (layer["mark"] if isinstance(layer["mark"], str) else layer["mark"]["type"]) == "rule"
    ]
    assert len(rules) == 1
    assert rules[0]["mark"]["opacity"] == 0.9


def test_response_profile_chart_target_band_is_more_transparent():
    # Chris 2026-12-16: range fill more transparent (was 0.2).
    chart = response_profile_chart(_profile_spec(), _profiles()[0], _training())
    spec = chart.to_dict()
    strip = spec["vconcat"][1]
    band = next(
        layer for layer in strip["layer"]
        if isinstance(layer["mark"], dict)
        and layer["mark"]["type"] == "rect"
        and layer["mark"].get("color") == "#4ADE80"
    )
    assert band["mark"]["opacity"] == 0.1


def test_response_profile_chart_predictions_on_top_every_strip():
    # Chris 2026-12-16 (round 3): ALL points are the last layer of every
    # strip — the prediction interval must never sit above a point and block
    # its hover tooltip.
    chart = response_profile_chart(_profile_spec(), _profiles()[0], _training())
    spec = chart.to_dict()
    for strip in spec["vconcat"]:
        marks = _strip_marks(strip)
        assert marks[-1] == "point"
        # every point mark belongs to the trailing run (nothing point-like
        # underneath it in the stack)
        first_point = marks.index("point")
        assert all(m == "point" for m in marks[first_point:])
    # ...and the target strip ends with both points (target centre, then
    # predicted on top)
    assert _strip_marks(spec["vconcat"][1])[-2:] == ["point", "point"]


def test_response_profile_chart_points_are_twice_as_big():
    # Chris 2026-12-16 (round 2): all points twice as big. Altair point
    # `size` is area in px^2; diameter 2x needs 4x the area (60 -> 240).
    chart = response_profile_chart(_profile_spec(), _profiles()[0], _training())
    spec = chart.to_dict()
    sizes = set()
    for strip in spec["vconcat"]:
        for layer in strip["layer"]:
            mark = layer["mark"] if isinstance(layer["mark"], dict) else {"type": layer["mark"]}
            if mark["type"] == "point":
                sizes.add(mark.get("size"))
    assert sizes == {240}


def test_response_profile_chart_whisker_lines_are_thicker():
    # Chris 2026-12-16 (round 2): whisker lines thicker (default 2px) so
    # they show behind the red prediction interval.
    chart = response_profile_chart(_profile_spec(), _profiles()[0], _training())
    spec = chart.to_dict()
    strip = spec["vconcat"][0]
    box = next(
        layer for layer in strip["layer"]
        if (layer["mark"] if isinstance(layer["mark"], str) else layer["mark"]["type"]) == "boxplot"
    )
    assert box["mark"]["rule"] == {"strokeWidth": 4}


def test_response_profile_chart_ci_rule_is_thinner():
    # Chris 2026-12-16 (round 2): prediction-interval bar thinner so it
    # covers less of the strip (6px -> 3px).
    chart = response_profile_chart(_profile_spec(), _profiles()[0], _training())
    spec = chart.to_dict()
    strip = spec["vconcat"][0]  # yield: CI present (std 2.0)
    rules = [
        layer for layer in strip["layer"]
        if (layer["mark"] if isinstance(layer["mark"], str) else layer["mark"]["type"]) == "rule"
    ]
    assert len(rules) == 1
    assert rules[0]["mark"]["size"] == 3

# --------------------------------------------------------------------------
# Pareto front (M5): direction-aware dominance over optimize-role responses
# --------------------------------------------------------------------------


def test_pareto_front_2d_max_min_positively_correlated_is_upward_sloping():
    # (maximize yield, minimize cost): front sorted by yield has cost
    # non-decreasing — higher yield comes at higher cost (Markowitz-style).
    points = [(1.0, 2.0), (2.0, 4.0), (3.0, 6.0), (2.5, 9.0)]
    objectives = [("maximize", None), ("minimize", None)]
    idx = pareto_front_indices(points, objectives)
    assert idx == [0, 1, 2]  # (2.5, 9.0) dominated by (3.0, 6.0)


def test_pareto_front_2d_anticorrelated_collapses_to_single_point():
    points = [(1.0, 10.0), (2.0, 5.0), (3.0, 1.0)]
    objectives = [("maximize", None), ("minimize", None)]
    assert pareto_front_indices(points, objectives) == [2]


def test_pareto_front_target_direction_uses_abs_distance_to_target():
    # target 95: |v - 95| closer is better; yield breaks distance ties.
    points = [(50.0, 90.0), (60.0, 96.0), (55.0, 94.0)]
    objectives = [("maximize", None), ("target", 95.0)]
    # (60, 96): best yield AND closest to target → dominates everything.
    assert pareto_front_indices(points, objectives) == [1]


def test_pareto_front_target_tie_broken_by_other_objective():
    # |90-95| == |100-95| == 5; yield breaks the tie.
    points = [(50.0, 90.0), (60.0, 100.0)]
    objectives = [("maximize", None), ("target", 95.0)]
    assert pareto_front_indices(points, objectives) == [1]


def test_pareto_front_identical_points_never_dominate_each_other():
    points = [(1.0, 5.0), (1.0, 5.0)]
    objectives = [("maximize", None), ("minimize", None)]
    assert pareto_front_indices(points, objectives) == [0, 1]


def test_pareto_front_empty_points_returns_empty():
    assert pareto_front_indices([], [("maximize", None)]) == []


def test_pareto_front_single_point_is_its_own_front():
    assert pareto_front_indices([(5.0, 2.0)], [("maximize", None), ("minimize", None)]) == [0]


def test_pareto_front_min_max_directions():
    points = [(5.0, 1.0), (3.0, 3.0), (1.0, 5.0)]  # (minimize cost, maximize yield)
    objectives = [("minimize", None), ("maximize", None)]
    assert pareto_front_indices(points, objectives) == [2]


def test_pareto_front_3d_target_participates_in_dominance():
    # A=(10,1,90) beats C on yield+cost but is 5 away from target;
    # B=(9,2,95) sits exactly on target and dominates C. A survives via cost.
    points = [(10.0, 1.0, 90.0), (9.0, 2.0, 95.0), (8.0, 3.0, 95.0)]
    objectives = [("maximize", None), ("minimize", None), ("target", 95.0)]
    assert pareto_front_indices(points, objectives) == [0, 1]


def test_pareto_front_returns_indices_in_input_order():
    points = [(3.0, 1.0), (1.0, 9.0), (2.0, 4.0)]
    objectives = [("maximize", None), ("minimize", None)]
    idx = pareto_front_indices(points, objectives)
    assert idx == sorted(idx)


def test_pareto_front_target_without_target_value_raises():
    with pytest.raises(ValueError, match="target"):
        pareto_front_indices([(1.0,)], [("target", None)])


# --------------------------------------------------------------------------
# Pareto figure (M5): pairwise response-space panels, mockup-4 layout
# --------------------------------------------------------------------------


def _pareto_spec(responses: list[dict]):
    return spec_from_dict(
        {
            "name": "pareto_demo",
            "predictors": [{"name": "x1", "min": 0.0, "max": 10.0}],
            "responses": responses,
        }
    )


def test_pareto_figure_blank_with_fewer_than_two_objectives():
    # 0 optimize responses (all monitor) and 1 optimize response → blank.
    mon = _pareto_spec([{"name": "m1", "direction": "maximize", "role": "monitor"}])
    assert len(pareto_figure(mon, [], []).axes) == 0
    one = _pareto_spec([{"name": "y", "direction": "maximize"}])
    assert len(pareto_figure(one, [(1.0,)], [(2.0,)]).axes) == 0


def test_pareto_figure_two_objectives_single_panel():
    spec = _pareto_spec([
        {"name": "yield", "direction": "maximize"},
        {"name": "cost", "direction": "minimize"},
    ])
    fig = pareto_figure(spec, [(1.0, 2.0), (3.0, 6.0)], [(2.0, 4.0)])
    assert isinstance(fig, matplotlib.figure.Figure)
    assert len(fig.axes) == 1


def test_pareto_figure_three_objectives_pairwise_panels():
    spec = _pareto_spec([
        {"name": "yield", "direction": "maximize"},
        {"name": "cost", "direction": "minimize"},
        {"name": "purity", "direction": "target", "target": 95.0, "band": 2.0},
    ])
    pts = [(1.0, 2.0, 90.0), (3.0, 6.0, 95.0)]
    assert len(pareto_figure(spec, pts, []).axes) == 3  # C(3,2)


def test_pareto_figure_four_objectives_six_panels():
    spec = _pareto_spec([
        {"name": "a", "direction": "maximize"},
        {"name": "b", "direction": "minimize"},
        {"name": "c", "direction": "maximize"},
        {"name": "d", "direction": "minimize"},
    ])
    pts = [(1.0, 2.0, 3.0, 4.0)]
    assert len(pareto_figure(spec, pts, []).axes) == 6  # C(4,2)


def test_pareto_figure_empty_points_still_renders_panels():
    spec = _pareto_spec([
        {"name": "yield", "direction": "maximize"},
        {"name": "cost", "direction": "minimize"},
    ])
    fig = pareto_figure(spec, [], [])
    assert len(fig.axes) == 1  # grid comes from the spec, not the data


def test_pareto_connects_front_only_for_two_directional_objectives():
    # Line is monotone only when the dominance space is exactly 2-D and
    # fully directional (no target objective — its raw projection zig-zags).
    assert pareto_connects_front([("maximize", None), ("minimize", None)]) is True
    assert pareto_connects_front([("minimize", None), ("maximize", None)]) is True
    assert pareto_connects_front([("maximize", None), ("target", 95.0)]) is False
    assert pareto_connects_front([("maximize", None), ("minimize", None), ("maximize", None)]) is False
    assert pareto_connects_front([("maximize", None)]) is False
    assert pareto_connects_front([]) is False


# --------------------------------------------------------------------------
# input dependence (M5 mockup 5): sensitivity of every response to every input
# --------------------------------------------------------------------------


DEP_SPEC = {
    "name": "deps",
    "predictors": [
        {"name": "x1", "min": 0.0, "max": 10.0},
        {"name": "x2", "min": 0.0, "max": 10.0},
        {"name": "grade", "levels": ["low", "med", "high"], "ordered": True},
        {"name": "supplier", "levels": ["A", "B", "C"]},
    ],
    "responses": [{"name": "y", "direction": "maximize"}],
}


def test_input_dependence_continuous_uses_spearman():
    spec = spec_from_dict(DEP_SPEC)
    frame = pd.DataFrame({
        "x1": [0.0, 1.0, 2.0, 3.0, 4.0],
        "x2": [4.0, 3.0, 2.0, 1.0, 0.0],
        "grade": ["low", "med", "low", "high", "med"],
        "supplier": ["A", "B", "A", "C", "B"],
        "y": [0.0, 2.0, 1.0, 4.0, 3.0],
    })
    deps = {d.name: d for d in input_dependence(spec, frame, "y")}
    # Spearman of x1=[0..4] vs y=[0,2,1,4,3] is exactly 0.8
    assert deps["x1"].value == pytest.approx(0.8)
    assert deps["x1"].metric == "rho"
    # x2 is the exact reverse of x1 -> -0.8
    assert deps["x2"].value == pytest.approx(-0.8)


def test_input_dependence_ordinal_encodes_levels():
    spec = spec_from_dict(DEP_SPEC)
    frame = pd.DataFrame({
        "x1": [0.0, 1.0, 2.0, 3.0, 4.0],
        "x2": [0.0, 1.0, 2.0, 3.0, 4.0],
        "grade": ["low", "med", "high", "low", "med"],
        "supplier": ["A", "B", "A", "C", "B"],
        "y": [0.0, 1.0, 2.0, 0.0, 1.0],
    })
    deps = {d.name: d for d in input_dependence(spec, frame, "y")}
    # encoded grade [0,1,2,0,1] vs y [0,1,2,0,1] -> perfect rank agreement
    assert deps["grade"].value == pytest.approx(1.0)
    assert deps["grade"].metric == "rho"


def test_input_dependence_nominal_uses_correlation_ratio():
    spec = spec_from_dict(DEP_SPEC)
    frame = pd.DataFrame({
        "x1": [0.0, 1.0, 2.0, 3.0, 4.0],
        "x2": [0.0, 1.0, 2.0, 3.0, 4.0],
        "grade": ["low", "med", "low", "high", "med"],
        "supplier": ["A", "B", "A", "C", "B"],
        "y": [1.0, 2.0, 1.0, 0.0, 2.0],
    })
    deps = {d.name: d for d in input_dependence(spec, frame, "y")}
    # supplier groups are each constant -> eta = 1.0 (groups explain all variance)
    assert deps["supplier"].value == pytest.approx(1.0)
    assert deps["supplier"].metric == "eta"


def test_input_dependence_sorted_by_absolute_value():
    spec = spec_from_dict(DEP_SPEC)
    frame = pd.DataFrame({
        "x1": [0.0, 1.0, 2.0, 3.0, 4.0],   # strong positive
        "x2": [0.0, 1.0, 2.0, 3.0, 4.0],   # identical -> tie with x1
        "grade": ["low", "med", "high", "low", "med"],
        "supplier": ["A", "A", "A", "B", "B"],
        "y": [4.0, 3.0, 2.0, 1.0, 0.0],     # strong negative
    })
    deps = input_dependence(spec, frame, "y")
    values = [d.value for d in deps]
    abs_values = [abs(v) for v in values]
    assert abs_values == sorted(abs_values, reverse=True)
    # stable sort: ties keep spec order (x1 before x2)
    names = [d.name for d in deps]
    assert names[:2] == ["x1", "x2"]


def test_input_dependence_degenerate_target_returns_empty():
    spec = spec_from_dict(DEP_SPEC)
    frame = pd.DataFrame({
        "x1": [0.0, 1.0, 2.0],
        "x2": [0.0, 1.0, 2.0],
        "grade": ["low", "med", "high"],
        "supplier": ["A", "B", "C"],
        "y": [float("nan")] * 3,
    })
    assert input_dependence(spec, frame, "y") == []
    frame2 = frame.assign(y=[1.0, float("nan"), float("nan")])
    assert input_dependence(spec, frame2, "y") == []


def test_input_dependence_constant_input_column_is_zero():
    spec = spec_from_dict(DEP_SPEC)
    frame = pd.DataFrame({
        "x1": [0.0, 1.0, 2.0, 3.0, 4.0],
        "x2": [2.0, 2.0, 2.0, 2.0, 2.0],   # constant -> no signal
        "grade": ["low", "med", "low", "high", "med"],
        "supplier": ["A", "B", "A", "C", "B"],
        "y": [0.0, 2.0, 1.0, 4.0, 3.0],
    })
    deps = {d.name: d for d in input_dependence(spec, frame, "y")}
    assert deps["x2"].value == 0.0



# --------------------------------------------------------------------------
# sensitivity-page figure builders (M5 mockup 5)
# --------------------------------------------------------------------------


def _dep_frame(y=None, x2=None):
    return pd.DataFrame({
        "x1": [0.0, 1.0, 2.0, 3.0, 4.0],
        "x2": x2 if x2 is not None else [4.0, 3.0, 2.0, 1.0, 0.0],
        "grade": ["low", "med", "low", "high", "med"],
        "supplier": ["A", "B", "A", "C", "B"],
        "y": y if y is not None else [0.0, 2.0, 1.0, 4.0, 3.0],
    })


def test_sensitivity_figure_one_bar_per_input():
    spec = spec_from_dict(DEP_SPEC)
    fig = sensitivity_figure(spec, _dep_frame(), "y")
    assert len(fig.axes) == 1
    assert len(fig.axes[0].patches) == 4  # one bar per predictor


def test_sensitivity_figure_blank_for_degenerate_target():
    spec = spec_from_dict(DEP_SPEC)
    fig = sensitivity_figure(spec, _dep_frame(y=[float("nan")] * 5), "y")
    assert len(fig.axes) == 0


def test_interaction_figure_surface_and_observed_points():
    import matplotlib.collections

    spec = spec_from_dict(DEP_SPEC)
    fig = interaction_figure(spec, _dep_frame(), "y", "x1", "x2")
    assert len(fig.axes) >= 1
    ax = fig.axes[0]
    scatters = [
        c for c in ax.collections
        if isinstance(c, matplotlib.collections.PathCollection)
    ]
    assert scatters and len(scatters[0].get_offsets()) == 5


def test_interaction_figure_blank_for_degenerate_target():
    spec = spec_from_dict(DEP_SPEC)
    fig = interaction_figure(spec, _dep_frame(y=[float("nan")] * 5), "y", "x1", "x2")
    assert len(fig.axes) == 0
    # constant response carries no surface information either
    fig = interaction_figure(spec, _dep_frame(y=[1.0] * 5), "y", "x1", "x2")
    assert len(fig.axes) == 0


# --------------------------------------------------------------------------
# candidate input values (Chris, 2026-12-15): the comparison table must be
# able to show the predictors that produced each predicted response, and the
# values must survive an app restart (they live in the iteration audit trail).
# --------------------------------------------------------------------------


def test_candidate_profiles_carries_input_values():
    records = _records([("c1", "optimal", 0.9, {"y": (2.0, 0.0)})])
    profiles = candidate_profiles(records)
    assert profiles[0].values == {"x1": 1.0}


def test_candidate_profiles_values_empty_when_record_lacks_them():
    rec = {"iteration": 1, "candidates": [
        {"run_id": "c1", "kind": "optimal", "score": 0.5, "predicted": {}}]}
    profiles = candidate_profiles([rec])
    assert profiles[0].values == {}


def test_profile_summary_frame_include_inputs_adds_predictor_columns():
    profiles = [
        CandidateProfile(run_id="c1", kind="optimal", score=0.9,
                        predicted={"yield": (50.0, 2.0)}, values={"x1": 3.5}),
        CandidateProfile(run_id="c2", kind="exploratory", score=0.4,
                        predicted={"yield": (30.0, 3.0)}),
    ]
    frame = profile_summary_frame(profiles, _profile_spec(), include_inputs=True)
    assert list(frame.columns) == ["generation", "run_id", "kind", "score", "x1",
                                   "yield ↑", "purity ◎", "cost ↓ ƒ"]
    assert frame["x1"].tolist()[0] == 3.5
    assert np.isnan(frame["x1"].tolist()[1])  # missing input -> blank cell


def test_profile_summary_frame_default_excludes_input_columns():
    frame = profile_summary_frame(_profiles(), _profile_spec())
    assert "x1" not in frame.columns


# -------------------------------------------------
# Correlations v2 (Chris, 2026-12-16): significance
# indicators + response-response / predictor-response
# tables + influence facets + interaction pairs.
# -------------------------------------------------

CORR_V2_SPEC = {
    "name": "corr_v2_demo",
    "predictors": [
        {"name": "x1", "min": 0.0, "max": 10.0},
        {"name": "x2", "min": 0.0, "max": 10.0},
        {"name": "x3", "min": 0.0, "max": 10.0},
        {"name": "grade", "levels": ["low", "med", "high"], "ordered": True},
        {"name": "supplier", "levels": ["A", "B", "C"]},
    ],
    "responses": [
        {"name": "y1", "direction": "maximize"},
        {"name": "y2", "direction": "minimize"},
    ],
}


def _corr_v2_frame(n: int = 24) -> pd.DataFrame:
    """x1/x2 perfectly anti-correlated; x3 perfectly correlated with x1;
    y2 = -y1 (so the response-response matrix is exactly -1 off-diagonal)."""
    x1 = np.arange(1.0, n + 1.0)
    return pd.DataFrame(
        {
            "x1": x1,
            "x2": x1[::-1].copy(),
            "x3": 0.5 * x1 + 2.0,
            "grade": np.tile(["low", "med", "high"], n // 3 + 1)[:n],
            "supplier": np.tile(["A", "B", "C"], n // 3 + 1)[:n],
            "y1": x1.copy(),
            "y2": -x1.copy(),
        }
    )


def _inter_spec():
    return spec_from_dict(
        {
            "name": "inter_demo",
            "predictors": [
                {"name": "x1", "min": 0.0, "max": 10.0},
                {"name": "x2", "min": 0.0, "max": 10.0},
                {"name": "x3", "min": 0.0, "max": 10.0},
                {"name": "supplier", "levels": ["A", "B", "C"]},
            ],
            "responses": [{"name": "y", "direction": "maximize"}],
        }
    )


def _inter_frame(n: int = 60) -> pd.DataFrame:
    """y is driven by the x1*x2 product term -> that pair must lead."""
    rng = np.random.default_rng(0)
    x1 = rng.normal(size=n)
    x2 = rng.normal(size=n)
    x3 = rng.normal(size=n)
    y = 2.0 * x1 * x2 + 0.1 * rng.normal(size=n)
    return pd.DataFrame(
        {
            "x1": x1,
            "x2": x2,
            "x3": x3,
            "supplier": np.tile(["A", "B", "C"], n // 3 + 1)[:n],
            "y": y,
        }
    )


def test_significance_p_two_sided_t_test():
    # r=0.9, n=10 -> t = r*sqrt((n-2)/(1-r^2)), df = n-2; p ~ 0.000387
    assert significance_p(0.9, 10) == pytest.approx(0.000387, rel=1e-2)
    # symmetry: the sign of r never changes p
    assert significance_p(-0.9, 10) == pytest.approx(significance_p(0.9, 10), rel=1e-12)
    assert significance_p(0.0, 30) == pytest.approx(1.0, rel=1e-6)


def test_significance_p_degenerate_inputs_are_neutral():
    # n <= 2: undefined -> neutral p=1 (never significant)
    assert significance_p(0.9, 2) == 1.0
    assert significance_p(0.9, 0) == 1.0
    # |r| >= 1: perfect correlation -> p=0
    assert significance_p(1.0, 10) == 0.0
    assert significance_p(-1.0, 10) == 0.0
    # NaN r -> neutral
    assert significance_p(float("nan"), 10) == 1.0


def test_significance_stars_thresholds():
    assert significance_stars(0.0) == "***"
    assert significance_stars(0.0009) == "***"
    assert significance_stars(0.0011) == "**"
    assert significance_stars(0.0101) == "*"
    assert significance_stars(0.0501) == ""
    assert significance_stars(1.0) == ""
    assert significance_stars(float("nan")) == ""


def test_format_corr_cell_signed_and_stars():
    assert format_corr_cell(0.7234, "***") == "+0.72***"
    assert format_corr_cell(-0.7234, "***") == "-0.72***"
    assert format_corr_cell(0.001, "") == "+0.00"
    # eta is non-negative: unsigned mode drops the leading sign
    assert format_corr_cell(0.523, "**", signed=False) == "0.52**"


def test_corr_cell_css_direction_and_sign():
    # blue = positive, red = negative (Chris, 2026-12-09; must not flip)
    css_pos = corr_cell_css(0.5)
    css_neg = corr_cell_css(-0.5)
    assert "background-color" in css_pos
    assert css_pos != css_neg
    # stronger |value| -> more saturated background
    assert corr_cell_css(1.0) != corr_cell_css(0.5)
    # NaN -> no highlight
    assert corr_cell_css(float("nan")) == ""


def test_eta_significance_p_anova_f_test():
    # three well-separated groups -> p ~ 0
    groups = np.repeat([0, 1, 2], 10)
    vals = np.concatenate([np.full(10, 0.0), np.full(10, 3.0), np.full(10, 6.0)])
    assert eta_significance_p(groups, vals) == pytest.approx(0.0, abs=1e-6)
    # identical values across groups -> neutral p=1
    assert eta_significance_p(np.repeat([0, 1, 2], 5), np.zeros(15)) == pytest.approx(1.0, rel=1e-6)
    # single group -> neutral
    assert eta_significance_p(np.zeros(5), np.arange(5.0)) == 1.0


def test_predictor_covariance_table_shape_and_diagonal():
    spec = spec_from_dict(CORR_V2_SPEC)
    frame = _corr_v2_frame()
    table = predictor_covariance_table(spec, frame)
    # unordered nominal (supplier) excluded; correlatable predictors in spec order
    assert list(table.index) == ["x1", "x2", "x3", "grade"]
    assert list(table.columns) == ["x1", "x2", "x3", "grade"]
    for nm in ["x1", "x2", "x3", "grade"]:
        assert table.loc[nm, nm] == "+1.00***"


def test_predictor_covariance_table_stars_on_strong_pairs():
    spec = spec_from_dict(CORR_V2_SPEC)
    frame = _corr_v2_frame()
    table = predictor_covariance_table(spec, frame)
    # x2 = reversed(x1): perfectly anti-correlated
    assert table.loc["x1", "x2"] == "-1.00***"
    assert table.loc["x2", "x1"] == "-1.00***"
    # x3 = 0.5*x1 + 2: perfectly correlated
    assert table.loc["x1", "x3"] == "+1.00***"


def test_predictor_covariance_table_cluster_toggle():
    spec = spec_from_dict(CORR_V2_SPEC)
    frame = _corr_v2_frame()
    unclustered = predictor_covariance_table(spec, frame, cluster=False)
    clustered = predictor_covariance_table(spec, frame, cluster=True)
    assert set(clustered.index) == set(unclustered.index)
    assert set(clustered.columns) == set(unclustered.columns)
    # order-insensitive value content identical
    assert sorted(clustered.values.flatten()) == sorted(unclustered.values.flatten())


def test_response_response_table_square_and_significant():
    spec = spec_from_dict(CORR_V2_SPEC)
    frame = _corr_v2_frame()
    table = response_response_table(spec, frame)
    labels = [_response_label(rs) for rs in spec.responses]
    assert list(table.index) == labels
    assert list(table.columns) == labels
    # y2 = -y1 -> perfectly anti-correlated off-diagonal
    assert table.loc[labels[0], labels[1]] == "-1.00***"
    assert table.loc[labels[1], labels[0]] == "-1.00***"


def test_predictor_response_table_rows_predictors_cols_responses():
    spec = spec_from_dict(CORR_V2_SPEC)
    frame = _corr_v2_frame()
    table = predictor_response_table(spec, frame)
    # rows = ALL predictors (unordered nominal included, via eta)
    assert list(table.index) == ["x1", "x2", "x3", "grade", "supplier"]
    labels = [_response_label(rs) for rs in spec.responses]
    assert list(table.columns) == labels
    # continuous predictor: signed rho
    assert table.loc["x1", labels[0]] == "+1.00***"
    # unordered nominal: unsigned eta (no leading "+")
    assert not table.loc["supplier", labels[0]].startswith("+")


def test_influence_facet_chart_one_panel_per_response():
    spec = spec_from_dict(CORR_V2_SPEC)
    frame = _corr_v2_frame()
    chart = influence_facet_chart(spec, frame)
    d = chart.to_dict()
    assert len(d["vconcat"]) == len(spec.responses)


def test_influence_facet_chart_panels_have_bounded_explicit_width():
    # Same nested-composition overflow as the response charts (2026-12-17
    # feedback): every influence panel carries an explicit bounded width so
    # the chart never exceeds the main area horizontally.
    chart = influence_facet_chart(spec_from_dict(CORR_V2_SPEC), _corr_v2_frame())
    d = chart.to_dict()
    widths = [panel.get("width") for panel in d["vconcat"]]
    assert widths and all(w is not None for w in widths), "panels need explicit width"
    assert all(w == _CHART_WIDTH for w in widths)


def test_interaction_pairs_ranked_by_dr2():
    spec = _inter_spec()
    frame = _inter_frame()
    pairs = interaction_pairs(spec, frame, "y", k=5)
    assert 0 < len(pairs) <= 5
    # the planted x1*x2 product interaction leads the ranking
    assert set(pairs[0].pair) == {"x1", "x2"}
    dr2s = [pr.dr2 for pr in pairs]
    assert dr2s == sorted(dr2s, reverse=True)
    assert all(d >= 0.0 for d in dr2s)


def test_interaction_pairs_excludes_unordered_nominals():
    spec = _inter_spec()
    frame = _inter_frame()
    pairs = interaction_pairs(spec, frame, "y", k=50)
    for pr in pairs:
        a, b = pr.pair
        assert a != "supplier" and b != "supplier"


COH_SPEC = {
    "name": "coh_demo",
    "predictors": [
        {"name": "x1", "min": 0.0, "max": 10.0},
        {"name": "x2", "min": 0.0, "max": 10.0},
        {"name": "x3", "min": 0.0, "max": 10.0},
        {"name": "x4", "min": 0.0, "max": 10.0},
    ],
    "responses": [
        {"name": "y1", "direction": "maximize"},
        {"name": "y2", "direction": "maximize"},
        {"name": "y3", "direction": "maximize"},
    ],
}


def _coh_frame(n: int = 60) -> pd.DataFrame:
    """y1/y2 plant the SAME x1*x2 interaction; y3 plants x3*x4 instead."""
    rng = np.random.default_rng(0)
    x1 = rng.normal(size=n)
    x2 = rng.normal(size=n)
    x3 = rng.normal(size=n)
    x4 = rng.normal(size=n)
    return pd.DataFrame(
        {
            "x1": x1,
            "x2": x2,
            "x3": x3,
            "x4": x4,
            "y1": 2.0 * x1 * x2 + 0.1 * rng.normal(size=n),
            "y2": 2.0 * x1 * x2 + 0.1 * rng.normal(size=n),
            "y3": 2.0 * x3 * x4 + 0.1 * rng.normal(size=n),
        }
    )


def test_interaction_coherence_counts_topk_membership_across_responses():
    spec = spec_from_dict(COH_SPEC)
    frame = _coh_frame()
    coh = interaction_coherence(spec, frame, k=1)
    # x1*x2 is planted in y1 AND y2 (2 of 3 responses); x3*x4 only in y3
    assert coh[("x1", "x2")] == pytest.approx(2.0 / 3.0)
    assert coh[("x3", "x4")] == pytest.approx(1.0 / 3.0)
    # untrained pairs never lead any response -> absent from the map
    assert set(coh) == {("x1", "x2"), ("x3", "x4")}


def test_interaction_coherence_single_response_study_is_all_one():
    spec = _inter_spec()  # exactly one response
    frame = _inter_frame()
    coh = interaction_coherence(spec, frame, k=1)
    # the planted x1*x2 leads the only response -> 1/1
    assert set(coh) == {("x1", "x2")}
    assert coh[("x1", "x2")] == pytest.approx(1.0)


def test_interaction_coherence_skips_degenerate_responses():
    # a constant response carries no interaction signal -> excluded from the
    # denominator, so coherence reflects the informative responses only
    spec = spec_from_dict(
        {
            "name": "coh_degenerate",
            "predictors": [
                {"name": "x1", "min": 0.0, "max": 10.0},
                {"name": "x2", "min": 0.0, "max": 10.0},
            ],
            "responses": [
                {"name": "y_flat", "direction": "maximize"},
                {"name": "y_signal", "direction": "maximize"},
            ],
        }
    )
    n = 30
    x1 = np.arange(n, dtype=float)
    x2 = x1[::-1].copy()
    frame = pd.DataFrame(
        {"x1": x1, "x2": x2, "y_flat": np.zeros(n), "y_signal": 2.0 * x1 * x2}
    )
    coh = interaction_coherence(spec, frame, k=1)
    # only y_signal counts: the planted pair is 1/1, not 1/2
    assert set(coh) == {("x1", "x2")}
    assert coh[("x1", "x2")] == pytest.approx(1.0)


def test_interaction_coherence_map_carries_denominator():
    # the coherence map must expose n_responses (informative response count)
    # so the UI can render count-based noise bands (Chris, 2026-12-16)
    spec = spec_from_dict(COH_SPEC)
    frame = _coh_frame()
    coh = interaction_coherence(spec, frame, k=1)
    assert coh.n_responses == 3
    frame["y3"] = 1.0  # constant -> degenerate, excluded from the denominator
    assert interaction_coherence(spec, frame, k=1).n_responses == 2


def test_coherence_band_thresholds():
    # k = round(coherence * n_responses): >=5 green, ==4 yellow, <=3 red
    assert coherence_band(5 / 17, 17) == "green"
    assert coherence_band(1.0, 17) == "green"
    assert coherence_band(4 / 17, 17) == "yellow"
    assert coherence_band(3 / 17, 17) == "red"
    assert coherence_band(0.0, 17) == "red"
    assert coherence_band(0.5, 0) == "neutral"  # no informative responses
    assert coherence_band(float("nan"), 17) == "neutral"


def test_coherence_cell_css_bands():
    green = coherence_cell_css(5 / 17, 17)
    yellow = coherence_cell_css(4 / 17, 17)
    red = coherence_cell_css(3 / 17, 17)
    assert green and yellow and red
    assert len({green, yellow, red}) == 3
    assert coherence_cell_css(0.5, 0) == ""  # neutral -> no background


def _cluster_spec():
    return spec_from_dict(
        {
            "name": "cl_demo",
            "predictors": [{"name": f"x{i}", "min": 0.0, "max": 1.0} for i in range(1, 7)],
            "responses": [{"name": "y", "direction": "maximize"}],
        }
    )


def _cluster_frame(n: int = 40) -> pd.DataFrame:
    """x1-x3 share a latent factor, x4-x5 share another, x6 is independent."""
    rng = np.random.default_rng(11)
    base_a = rng.normal(size=n)
    base_b = rng.normal(size=n)
    return pd.DataFrame(
        {
            "x1": base_a,
            "x2": base_a + 0.1 * rng.normal(size=n),
            "x3": base_a + 0.2 * rng.normal(size=n),
            "x4": base_b,
            "x5": base_b + 0.1 * rng.normal(size=n),
            "x6": rng.normal(size=n),
        }
    )


def test_cluster_labels_groups_planted_blocks():
    labels = cluster_labels(_cluster_spec(), _cluster_frame())
    assert labels["x1"] == labels["x2"] == labels["x3"]
    assert labels["x4"] == labels["x5"]
    assert labels["x6"] not in (labels["x1"], labels["x4"])
    assert len(set(labels.values())) == 3


def test_cluster_labels_threshold_controls_granularity():
    frame = _cluster_frame()
    # tight threshold: nothing merges -> one cluster per predictor
    assert len(set(cluster_labels(_cluster_spec(), frame, threshold=0.0).values())) == 6
    # loose threshold: everything merges into one cluster
    assert len(set(cluster_labels(_cluster_spec(), frame, threshold=2.0).values())) == 1


def test_cluster_labels_empty_below_two_predictors():
    spec = spec_from_dict(
        {"name": "cl_one", "predictors": [{"name": "x1", "min": 0.0, "max": 1.0}],
         "responses": [{"name": "y", "direction": "maximize"}]}
    )
    frame = pd.DataFrame({"x1": [1.0, 2.0, 3.0]})
    assert cluster_labels(spec, frame) == {}


# -------------------------------------------------------------------------- #
# Model performance panel (2026-12-17): latest CV R² + ARD length-scale
# relevance, shaped headless in viz; the page layer only renders + colors.
# -------------------------------------------------------------------------- #

def _mp_iters():
    """Three iteration audit records with per-response cv_r2 dicts."""
    return [
        {"iteration": 1, "cv_r2": {"y1": 0.40, "y2": 0.90}},
        {"iteration": 2, "cv_r2": {"y1": 0.60, "y2": 0.85}},
        {"iteration": 3, "cv_r2": {"y1": 0.80, "y2": 0.30}},
    ]


def test_model_performance_frame_latest_delta_band():
    frame = model_performance_frame(_mp_iters())
    assert list(frame.columns) == ["Response", "Latest CV R²", "Δ vs previous", "Band"]
    # one row per response, ordered by latest CV R² descending
    assert list(frame["Response"]) == ["y1", "y2"]
    y1 = frame[frame["Response"] == "y1"].iloc[0]
    assert y1["Latest CV R²"] == pytest.approx(0.80)
    assert y1["Δ vs previous"] == pytest.approx(0.20)  # 0.80 - 0.60
    assert y1["Band"] == "green"  # >= 0.8 boundary is inclusive
    y2 = frame[frame["Response"] == "y2"].iloc[0]
    assert y2["Latest CV R²"] == pytest.approx(0.30)
    assert y2["Δ vs previous"] == pytest.approx(-0.55)  # 0.30 - 0.85
    assert y2["Band"] == "red"


def test_model_performance_frame_band_boundaries():
    iters = [{"iteration": 1,
              "cv_r2": {"y0": 0.8, "y1": 0.7999, "y2": 0.5, "y3": 0.4999}}]
    frame = model_performance_frame(iters)
    bands = dict(zip(frame["Response"], frame["Band"]))
    assert bands == {"y0": "green", "y1": "yellow", "y2": "yellow", "y3": "red"}


def test_model_performance_frame_single_observation_delta_is_nan():
    frame = model_performance_frame([{"iteration": 1, "cv_r2": {"y": 0.9}}])
    assert len(frame) == 1
    assert pd.isna(frame.iloc[0]["Δ vs previous"])


def test_model_performance_frame_empty_without_cv_r2():
    frame = model_performance_frame([{"iteration": 1, "candidates": []}])
    assert frame.empty
    assert list(frame.columns) == ["Response", "Latest CV R²", "Δ vs previous", "Band"]


def test_model_performance_frame_skips_none_cv_r2_values():
    # The CLI writes None into cv_r2 for responses whose CV R² is NaN
    # (fewer than 4 training rows) — see the cv_map in cli.py. The frame
    # builder must skip those entries instead of float(None) (Chris hit this
    # on the analyze page with real study data, 2026-12-17).
    iters = [
        {"iteration": 1, "cv_r2": {"y": None, "z": 0.40}},
        {"iteration": 2, "cv_r2": {"y": 0.85, "z": None}},
    ]
    frame = model_performance_frame(iters)
    # each response has exactly one usable observation -> delta NaN
    assert list(frame["Response"]) == ["y", "z"]  # latest-descending
    y = frame[frame["Response"] == "y"].iloc[0]
    assert y["Latest CV R²"] == pytest.approx(0.85)
    assert pd.isna(y["Δ vs previous"])
    assert y["Band"] == "green"
    z = frame[frame["Response"] == "z"].iloc[0]
    assert z["Latest CV R²"] == pytest.approx(0.40)
    assert pd.isna(z["Δ vs previous"])
    assert z["Band"] == "red"


def test_model_performance_frame_all_none_cv_r2_is_empty():
    # records whose cv_r2 values are all None contribute no rows
    frame = model_performance_frame([{"iteration": 1, "cv_r2": {"y": None}}])
    assert frame.empty
    assert list(frame.columns) == ["Response", "Latest CV R²", "Δ vs previous", "Band"]


def test_ard_relevance_frame_shares_bounds_and_layout():
    # Composite-kernel theta layout (ConstantKernel * Matern + WhiteKernel):
    # [log(constant), log(ls_1..d), log(noise)] — d+2 entries.
    theta_map = {
        "y1": [0.0, math.log(1e-2), 0.0, math.log(1e2), -9.21],  # d = 3
        "y2": [0.0, 0.0, 0.0, 0.0, 0.0],
    }
    frame = ard_relevance_frame(theta_map, ["x1", "x2", "x3"])
    assert list(frame.columns) == [
        "Response", "Predictor", "Length scale", "Relevance", "At bound",
    ]
    y1 = frame[frame["Response"] == "y1"].reset_index(drop=True)
    assert list(y1["Predictor"]) == ["x1", "x2", "x3"]
    assert y1["Length scale"].iloc[0] == pytest.approx(1e-2)
    assert y1["Length scale"].iloc[1] == pytest.approx(1.0)
    assert y1["Length scale"].iloc[2] == pytest.approx(1e2)
    assert list(y1["At bound"]) == ["lower", "", "upper"]
    # relevance = share of inverse length scales; sums to 1 per response
    inv = [100.0, 1.0, 0.01]
    for share, want in zip(y1["Relevance"], [i / sum(inv) for i in inv]):
        assert share == pytest.approx(want)
    assert y1["Relevance"].sum() == pytest.approx(1.0)
    y2 = frame[frame["Response"] == "y2"]
    assert y2["Relevance"].sum() == pytest.approx(1.0)
    assert all(v == pytest.approx(1 / 3) for v in y2["Relevance"])


def test_ard_relevance_frame_rejects_theta_layout_mismatch():
    with pytest.raises(ValueError, match="layout"):
        ard_relevance_frame({"y1": [0.0, 0.0]}, ["x1", "x2", "x3"])


def test_ard_relevance_frame_empty():
    frame = ard_relevance_frame({}, ["x1"])
    assert frame.empty
    assert list(frame.columns) == [
        "Response", "Predictor", "Length scale", "Relevance", "At bound",
    ]


def test_band_cell_css_bands():
    assert band_cell_css("green") == "background-color: rgba(44, 160, 44, 0.400)"
    assert band_cell_css("yellow") == "background-color: rgba(255, 200, 0, 0.400)"
    assert band_cell_css("red") == "background-color: rgba(200, 36, 35, 0.400)"
    assert band_cell_css("") == ""
    assert band_cell_css("nonsense") == ""
