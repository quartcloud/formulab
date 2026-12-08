"""Tests for formulab.encoding — mixed-type predictor encoding/decoding."""

import numpy as np
import pandas as pd

from formulab.encoding import Encoding
from formulab.spec import CategoricalSpec, PredictorSpec, ResponseSpec, StudySpec


def _spec():
    return StudySpec(
        name="enc",
        predictors=(
            PredictorSpec(name="x", min=0.0, max=1.0),
            CategoricalSpec(name="supplier", levels=("A", "B", "C")),
            CategoricalSpec(name="temp", levels=("low", "med", "high"), ordered=True),
        ),
        responses=(ResponseSpec(name="y"),),
    )


def test_column_layout_stable_and_deterministic():
    e1 = Encoding(_spec())
    e2 = Encoding(_spec())
    assert e1.columns == e2.columns
    # continuous first (spec order), then one-hot for unordered, ordinal col for ordered
    assert e1.columns[0] == "x"
    assert ["supplier_A", "supplier_B", "supplier_C"] == e1.columns[1:4]
    assert e1.columns[4] == "temp_ordinal"


def test_encode_one_hot_and_ordinal():
    e = Encoding(_spec())
    row = e.encode({"x": 0.5, "supplier": "B", "temp": "high"})
    assert np.allclose(row, [0.5, 0.0, 1.0, 0.0, 2.0])


def test_encode_decode_roundtrip():
    e = Encoding(_spec())
    values = {"x": 0.25, "supplier": "C", "temp": "low"}
    decoded = e.decode(e.encode(values))
    assert np.isclose(decoded["x"], 0.25)
    assert decoded["supplier"] == "C"
    assert decoded["temp"] == "low"


def test_encode_batch_shape():
    e = Encoding(_spec())
    rows = [
        {"x": 0.1, "supplier": "A", "temp": "med"},
        {"x": 0.9, "supplier": "C", "temp": "high"},
    ]
    mat = e.encode_batch(rows)
    assert mat.shape == (2, len(e.columns))


def test_encode_rejects_unknown_level():
    e = Encoding(_spec())
    try:
        e.encode({"x": 0.5, "supplier": "Z", "temp": "low"})
        raise AssertionError("expected ValueError")
    except ValueError as exc:
        assert "level" in str(exc)


# --- encode_frame: vectorized whole-frame path (benchmark-scale memory fix) ---
#
# The 4 GB box OOM-killed two MTR grids on rf2 (7679 x 584): knn_oracle called
# encode_batch(df.to_dict("records")) every round, churning ~300 MB of boxed
# Python objects per call. encode_frame extracts columns directly instead.


def _frame(n: int = 8, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    return pd.DataFrame(
        {
            "x": rng.uniform(0.0, 1.0, n),
            "supplier": rng.choice(["A", "B", "C"], n),
            "temp": rng.choice(["low", "med", "high"], n),
        }
    )


def test_encode_frame_matches_rowwise_path():
    e = Encoding(_spec())
    df = _frame()
    assert np.array_equal(e.encode_frame(df), e.encode_batch(df.to_dict("records")))


def test_encode_frame_matches_rowwise_path_random():
    e = Encoding(_spec())
    for seed in range(5):
        df = _frame(n=64, seed=seed)
        assert np.array_equal(e.encode_frame(df), e.encode_batch(df.to_dict("records")))


def test_encode_frame_empty_frame():
    e = Encoding(_spec())
    df = _frame(n=0)
    mat = e.encode_frame(df)
    assert mat.shape == (0, len(e.columns))


def test_encode_frame_rejects_unknown_level():
    e = Encoding(_spec())
    df = _frame(n=4)
    df.loc[0, "supplier"] = "Z"
    try:
        e.encode_frame(df)
        raise AssertionError("expected ValueError")
    except ValueError as exc:
        assert "level" in str(exc)
