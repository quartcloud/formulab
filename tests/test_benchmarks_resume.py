"""RED: the phase-4.5 grid must survive OOM kills.

The 2026-12-08 MTR grid died at 192/288 runs (SIGKILL on the 4 GB box)
with every result held in memory — _write_and_summarize only runs after
the last dataset, so three hours of work existed solely in the stdout log.
The harness must append each dataset's rows to results{suffix}.csv as it
finishes them, and skip datasets already complete on disk when restarted.
"""

from __future__ import annotations

import importlib.util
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
