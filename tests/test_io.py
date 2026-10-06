"""Tests for formulab.io — dataset CSV roundtrip."""

import pandas as pd
import pytest

from formulab.dataset import Dataset, Run
from formulab.io import load_runs, save_dataset
from formulab.spec import PredictorSpec, ResponseSpec, StudySpec


@pytest.fixture()
def spec():
    return StudySpec(
        name="s",
        predictors=(
            PredictorSpec(name="a", min=0.0, max=10.0),
            PredictorSpec(name="b", min=0.0, max=10.0),
        ),
        responses=(ResponseSpec(name="y1"), ResponseSpec(name="y2")),
    )


def test_roundtrip_preserves_values(spec, tmp_path):
    ds = Dataset(spec)
    ds.add_run(Run("r1", {"a": 3.0, "b": 4.0}, {"y1": 5.5, "y2": 7.25}))
    ds.add_run(
        Run("r2", {"a": 1.0, "b": 2.0}, {"y1": None, "y2": 9.0})
    )

    path = tmp_path / "data.csv"
    save_dataset(ds, path)

    runs = load_runs(spec, path)
    assert [r.run_id for r in runs] == ["r1", "r2"]
    assert runs[0].values["a"] == 3.0
    assert runs[0].responses["y1"] == 5.5
    # missing response cell -> None, not NaN
    assert runs[1].responses["y1"] is None


def test_saved_csv_has_run_id_column(spec, tmp_path):
    ds = Dataset(spec)
    ds.add_run(Run("r1", {"a": 3.0, "b": 4.0}, {"y1": 5.5}))
    path = tmp_path / "data.csv"
    save_dataset(ds, path)

    frame = pd.read_csv(path)
    assert list(frame.columns) == ["run_id", "a", "b", "y1", "y2"]


def test_load_runs_validates_against_spec(spec, tmp_path):
    bad = tmp_path / "bad.csv"
    bad.write_text("run_id,a,b,y1\nr1,99.0,4.0,5.5\n")  # a out of bounds
    with pytest.raises(ValueError, match="out of bounds"):
        load_runs(spec, bad)


def test_load_runs_rejects_missing_run_id_column(spec, tmp_path):
    bad = tmp_path / "bad.csv"
    bad.write_text("a,b,y1\n3.0,4.0,5.5\n")
    with pytest.raises(ValueError, match="run_id"):
        load_runs(spec, bad)
