"""Tests for formulab.cli — end-to-end optimize command."""

import json
import subprocess
import sys

import numpy as np
import pandas as pd


def _run_cli(*args):
    return subprocess.run(
        [sys.executable, "-m", "formulab"] + list(args),
        capture_output=True,
        text=True,
        timeout=300,
        check=False,
    )


SPEC = {
    "name": "quad",
    "predictors": [{"name": "x", "min": 0.0, "max": 1.0}],
    "responses": [{"name": "y"}],
}


def _write_inputs(tmp_path):
    (tmp_path / "study.json").write_text(json.dumps(SPEC))
    # y = -(x-0.3)^2 sampled at 25 points
    import numpy as np

    rng = np.random.default_rng(11)
    x = np.sort(rng.uniform(0.0, 1.0, 25))
    y = -(x - 0.3) ** 2 + rng.normal(0.0, 0.005, 25)
    rows = "\n".join(f"r{i},{xi:.6f},{yi:.6f}" for i, (xi, yi) in enumerate(zip(x, y)))
    (tmp_path / "runs.csv").write_text("run_id,x,y\n" + rows + "\n")


def test_optimize_writes_candidates_csv(tmp_path):
    _write_inputs(tmp_path)
    out = tmp_path / "cands.csv"
    r = _run_cli(
        "optimize",
        "--spec", str(tmp_path / "study.json"),
        "--data", str(tmp_path / "runs.csv"),
        "--n", "3",
        "--seed", "0",
        "--out", str(out),
    )
    assert r.returncode == 0, r.stderr

    frame = pd.read_csv(out)
    assert len(frame) == 3
    # predictor columns + predicted mean/std per response
    assert "x" in frame.columns
    assert any(c.startswith("y_") for c in frame.columns)
    xs = frame["x"].to_numpy()
    assert np.all((xs >= 0.0) & (xs <= 1.0))


def test_optimize_is_deterministic_under_seed(tmp_path):
    _write_inputs(tmp_path)
    out1, out2 = tmp_path / "c1.csv", tmp_path / "c2.csv"
    for out in (out1, out2):
        r = _run_cli(
            "optimize",
            "--spec", str(tmp_path / "study.json"),
            "--data", str(tmp_path / "runs.csv"),
            "--n", "3",
            "--seed", "5",
            "--out", str(out),
        )
        assert r.returncode == 0, r.stderr
    assert pd.read_csv(out1).equals(pd.read_csv(out2))


def test_optimize_fails_cleanly_on_bad_data(tmp_path):
    (tmp_path / "study.json").write_text(json.dumps(SPEC))
    bad = tmp_path / "bad.csv"
    bad.write_text("run_id,x,y\nr1,9.9,0.5\n")  # x out of bounds
    r = _run_cli(
        "optimize",
        "--spec", str(tmp_path / "study.json"),
        "--data", str(bad),
        "--n", "2",
        "--out", str(tmp_path / "c.csv"),
    )
    assert r.returncode != 0
    assert "out of bounds" in (r.stderr + r.stdout)
