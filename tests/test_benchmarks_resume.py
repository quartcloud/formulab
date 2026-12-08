"""RED: the phase-4.5 grid must survive OOM kills.

The 2026-12-08 MTR grid died at 192/288 runs (SIGKILL on the 4 GB box)
with every result held in memory — _write_and_summarize only runs after
the last dataset, so three hours of work existed solely in the stdout log.
The harness must append each dataset's rows to results{suffix}.csv as it
finishes them, and skip datasets already complete on disk when restarted.
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pandas as pd


def _load_harness():
    path = Path(__file__).resolve().parent.parent / "benchmarks" / "run_benchmarks.py"
    spec = importlib.util.spec_from_file_location("formulab_run_benchmarks_resume", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _rows(name: str, n: int) -> list[dict]:
    return [{"dataset": name, "seed": i, "final_best": float(i)} for i in range(n)]


def test_append_results_creates_then_appends(tmp_path, monkeypatch):
    harness = _load_harness()
    monkeypatch.setattr(harness, "RESULTS", tmp_path)
    out = tmp_path / "results_t.csv"
    harness._append_results(_rows("a", 2), "_t")
    harness._append_results(_rows("b", 3), "_t")
    df = pd.read_csv(out)
    assert len(df) == 5
    assert sorted(df["dataset"].unique()) == ["a", "b"]
    assert out.read_text().count("dataset,") == 1  # header written once


def test_append_results_empty_is_noop(tmp_path, monkeypatch):
    harness = _load_harness()
    monkeypatch.setattr(harness, "RESULTS", tmp_path)
    harness._append_results([], "_t")
    assert not (tmp_path / "results_t.csv").exists()


def test_completed_datasets(tmp_path, monkeypatch):
    harness = _load_harness()
    monkeypatch.setattr(harness, "RESULTS", tmp_path)
    assert harness._completed_datasets("_t", expected=4) == set()  # no file yet
    harness._append_results(_rows("a", 4), "_t")
    harness._append_results(_rows("b", 2), "_t")
    assert harness._completed_datasets("_t", expected=4) == {"a"}
    assert harness._completed_datasets("_t", expected=2) == {"a", "b"}


def test_read_results_roundtrip(tmp_path, monkeypatch):
    harness = _load_harness()
    monkeypatch.setattr(harness, "RESULTS", tmp_path)
    assert harness._read_results("_t") == []
    harness._append_results(_rows("a", 2), "_t")
    rows = harness._read_results("_t")
    assert len(rows) == 2
    assert {r["dataset"] for r in rows} == {"a"}


def _fake_row(name: str, seed: int, cfg: dict) -> dict:
    return {
        "dataset": name,
        "method": "formulab",
        "model": "gp",
        "seed": seed,
        "pool_method": cfg["pool_method"],
        "refine_top_k": cfg["refine_top_k"],
        "warm_start": cfg["warm_start"],
        "final_best": 1.0,
        "final_gap_pct": 5.0,
        "mean_gap_pct_all": 5.0,
        "rounds_to_90pct": 3,
        "rounds_to_95pct": 4,
        "mean_round_s": 1.0,
        "final_cv_r2": 0.9,
    }


def _run_phase45_flow(harness, tmp_path, monkeypatch, datasets, seeds=1):
    """Drive main() end-to-end with a fake run_one; return the raw results df."""
    monkeypatch.setattr(harness, "RESULTS", tmp_path)
    monkeypatch.setattr(
        harness, "run_one", lambda name, method, seed, model="gp", **cfg: _fake_row(name, seed, cfg)
    )
    monkeypatch.setattr(
        sys,
        "argv",
        ["run_benchmarks", "--phase45", "--seeds", str(seeds), "--suffix", "_flow", "--datasets", *datasets],
    )
    harness.main()
    out = tmp_path / "results_flow.csv"
    return pd.read_csv(out) if out.exists() and out.stat().st_size > 0 else None


def test_phase45_flow_keeps_every_run_on_disk(tmp_path, monkeypatch):
    # A fresh full run must leave ALL rows on disk: the final
    # _write_and_summarize must not clobber the per-dataset appends with
    # the startup snapshot (2 datasets x 4 configs x 1 seed = 8 rows).
    harness = _load_harness()
    df = _run_phase45_flow(harness, tmp_path, monkeypatch, ["d1", "d2"])
    assert df is not None, "results_flow.csv missing/empty after successful run"
    assert len(df) == 8
    assert sorted(df["dataset"].unique()) == ["d1", "d2"]


def test_phase45_resume_flow_completes(tmp_path, monkeypatch):
    # Pre-existing complete dataset (d1) is skipped; the freshly run
    # dataset (d2) must survive to the final file (4 + 4 = 8 rows).
    harness = _load_harness()
    monkeypatch.setattr(harness, "RESULTS", tmp_path)
    cfg = {"pool_method": "uniform", "refine_top_k": 0, "warm_start": False}
    harness._append_results([_fake_row("d1", s, cfg) for s in range(4)], "_flow")
    df = _run_phase45_flow(harness, tmp_path, monkeypatch, ["d1", "d2"])
    assert df is not None
    assert len(df) == 8
    assert sorted(df["dataset"].unique()) == ["d1", "d2"]
