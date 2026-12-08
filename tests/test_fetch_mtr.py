"""MTR/UCI multi-objective dataset acquisition contracts (expanded benchmark suite).

TDD: these tests pin the fetch.py extension contract — OpenML acquisition map,
target column maps, ARFF parsing, and the per-dataset cleaning rules — before
the implementation exists.
"""

from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd

FETCH_PATH = Path(__file__).resolve().parents[1] / "benchmarks" / "fetch.py"


def _load_fetch():
    spec = importlib.util.spec_from_file_location("formulab_fetch", FETCH_PATH)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


fetch = _load_fetch()

# OpenML dataset ids: name -> (dataset_id, file_id). Verified 2026-12-08 by
# scanning the active OpenML dataset list and downloading each file.
OPENML_EXPECTED = {
    "andro": (41549, 21241893),
    "atp1d": (41550, 21241894),
    "atp7d": (41551, 21241895),
    "edm": (41552, 21241896),
    "enb": (41553, 21241897),
    "jura": (41554, 21241898),
    "osales": (41482, 21230439),
    "rf1": (41483, 21230440),
    "rf2": (41484, 21230441),
    "scm1d": (41485, 21230442),
    "scm20d": (41486, 21230443),
    "scpf": (41555, 21241899),
    "sf1": (41556, 21241900),
    "sf2": (41557, 21241901),
    "slump": (41558, 21241902),
    "wq": (41491, 21230448),
}

# Expected target counts per dataset (from the ARFF headers, verified).
TARGET_COUNTS = {
    "andro": 6, "atp1d": 6, "atp7d": 6, "edm": 2, "enb": 2, "jura": 7,
    "osales": 12, "rf1": 8, "rf2": 8, "scm1d": 16, "scm20d": 16, "scpf": 3,
    "sf1": 3, "sf2": 3, "slump": 3, "wq": 14,
}


def test_openml_ids_complete():
    assert fetch.OPENML_IDS == OPENML_EXPECTED


def test_mtr_targets_complete():
    assert set(fetch.MTR_TARGETS) == set(TARGET_COUNTS)
    for name, count in TARGET_COUNTS.items():
        targets = fetch.MTR_TARGETS[name]
        assert len(targets) == count
        assert len(set(targets)) == count  # no duplicate names


def test_uci_targets():
    assert fetch.UCI_TARGETS["air_quality"] == [
        "CO(GT)", "NMHC(GT)", "C6H6(GT)", "NOx(GT)", "NO2(GT)",
    ]
    assert fetch.UCI_TARGETS["appliances"] == ["Appliances", "lights"]


def test_read_openml_arff(tmp_path):
    """ARFF reader: column order preserved, '?' parsed as missing, nominal kept as str."""
    arff = tmp_path / "synthetic.arff"
    arff.write_text(
        "@relation 'synthetic'\n"
        "@attribute 'x1' numeric\n"
        "@attribute 'x2' numeric\n"
        "@attribute 'cat' {'A','B'}\n"
        "@attribute 'y1' numeric\n"
        "@attribute 'y2' numeric\n"
        "@data\n"
        "1,2,A,3,4\n"
        "?,5,B,?,6\n"
        "3,4,A,5,6\n"
    )
    df = fetch._read_openml_arff(arff)
    assert list(df.columns) == ["x1", "x2", "cat", "y1", "y2"]
    assert len(df) == 3
    assert df["x1"].isna().sum() == 1  # '?' parsed as missing
    assert set(df["cat"].astype(str)) == {"A", "B"}


def test_drop_constant_features():
    """atp1d/atp7d carry 41 constant columns; PredictorSpec requires min < max,
    so constant *feature* columns are dropped — constant *targets* are kept."""
    df = pd.DataFrame({
        "const": [1.0, 1.0, 1.0],
        "vary": [1.0, 2.0, 3.0],
        "y1": [1.0, 2.0, 3.0],
        "y2": [5.0, 5.0, 5.0],  # constant target column: kept, it is a response
    })
    out = fetch._drop_constant_features(df, targets=["y1", "y2"])
    assert "const" not in out.columns
    assert "vary" in out.columns
    assert "y2" in out.columns


def test_impute_median_features():
    """osales has missing values in every row: median-impute features, targets untouched."""
    df = pd.DataFrame({
        "f1": [1.0, np.nan, 3.0],
        "f2": [np.nan, 2.0, 4.0],
        "y": [1.0, 2.0, 3.0],
    })
    out = fetch._impute_median_features(df, targets=["y"])
    assert out["f1"].isna().sum() == 0
    assert out["f1"].tolist() == [1.0, 2.0, 3.0]  # median of non-missing = 2
    assert out["f2"].tolist() == [3.0, 2.0, 4.0]  # median of non-missing = 3
    assert out["y"].tolist() == [1.0, 2.0, 3.0]


def test_sentinel_to_nan():
    """air_quality encodes missing as -200; the sentinel must become NaN."""
    df = pd.DataFrame({"a": [1.0, -200, 3.0], "b": [-200, 2.0, -200]})
    out = fetch._sentinel_to_nan(df, -200)
    assert out["a"].isna().sum() == 1
    assert out["b"].isna().sum() == 2


def test_cast_cats_handles_string_levels(monkeypatch):
    """sf1/sf2 nominal columns hold string levels ('B','C',...); _cast_cats must
    not force them through int()."""
    monkeypatch.setitem(fetch.CATEGORICAL_COLS, "synthetic", {"cat": False, "num": False})
    df = pd.DataFrame({"cat": pd.Series(["B", "C", "B"]), "num": pd.Series([1, 2, 3])})
    out = fetch._cast_cats(df, "synthetic")
    assert out["cat"].tolist() == ["B", "C", "B"]
    assert out["num"].tolist() == ["1", "2", "3"]


def test_build_spec_multi_objective_minimize():
    """New multi-objective datasets: every response is a minimize direction."""
    df = pd.DataFrame({"x1": [1.0, 2.0], "DFlow": [1.0, 2.0], "DGap": [3.0, 4.0]})
    spec = fetch.build_spec("edm", df)
    assert [(r["name"], r["direction"]) for r in spec["responses"]] == [
        ("DFlow", "minimize"), ("DGap", "minimize"),
    ]
    assert [p["name"] for p in spec["predictors"]] == ["x1"]


def test_build_spec_categorical_string_levels():
    """sf1 nominal predictors become categorical specs with string levels."""
    df = pd.DataFrame({
        "mod_zurich_class": pd.Series(["B", "C"]),
        "x1": [1.0, 2.0],
        "c_class": [0, 1],
        "m_class": [1, 2],
        "x_class": [0, 1],
    })
    spec = fetch.build_spec("sf1", df)
    cats = {p["name"]: p for p in spec["predictors"] if "levels" in p}
    assert cats["mod_zurich_class"]["levels"] == ["B", "C"]
    cont = {p["name"]: p for p in spec["predictors"] if "levels" not in p}
    assert cont["x1"] == {"name": "x1", "min": 1.0, "max": 2.0}
    assert [r["name"] for r in spec["responses"]] == ["c_class", "m_class", "x_class"]


def test_benchmark_names_include_new_datasets():
    """The public benchmark suite now includes all 18 new datasets."""
    from formulab import benchmarks as bench

    names = set(bench.BENCHMARK_NAMES)
    expected = set(OPENML_EXPECTED) | {"air_quality", "appliances"}
    assert expected <= names
