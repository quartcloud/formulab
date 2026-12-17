"""File-based study store (Phase 4: FR-1, FR-10, FR-12, NFR-4).

One directory per study under a root (env ``FORMULAB_HOME``, default
``~/.formulab``)::

    <root>/studies/<name>/spec.json         the StudySpec (canonical JSON)
    <root>/studies/<name>/status.json      archived flag + timestamps
    <root>/studies/<name>/runs.jsonl       append-only run log (audit trail)
    <root>/studies/<name>/iterations.jsonl append-only optimize-iteration log

``runs.jsonl`` is append-only: re-ingesting a run id appends a new line, and
the *effective* view is last-wins per run id (first-appearance order).  That
keeps the full history for audit (NFR-4) while making the eventual SQLite swap
for the web UI cheap — the JSONL log is the source of truth.

Archive blocks writes (append_runs / append_iteration / ingest) but never
reads, so archived studies stay inspectable.
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

import pandas as pd

from formulab.dataset import Run, enrich_run, validate_run
from formulab.spec import CategoricalSpec, StudySpec, spec_from_dict, spec_to_dict

ENV_VAR = "FORMULAB_HOME"


def studies_root() -> Path:
    """Root directory holding all studies (env read at call time, not import)."""
    home = os.environ.get(ENV_VAR)
    base = Path(home) if home else Path.home() / ".formulab"
    return base / "studies"


def _validate_name(name: str) -> str:
    if not isinstance(name, str) or not name.strip() or name != name.strip():
        raise ValueError(f"invalid study name: {name!r}")
    if any(ch in name for ch in "/\\") or name in (".", ".."):
        raise ValueError(f"invalid study name {name!r}: path separators and '..' are not allowed")
    if any(ord(ch) < 32 for ch in name):
        raise ValueError(f"invalid study name {name!r}: control characters are not allowed")
    return name


def study_dir(name: str) -> Path:
    return studies_root() / _validate_name(name)


def constraints_path(name: str) -> Path:
    """Path of a study's persisted constraint profile (P4: sticks until changed)."""
    return study_dir(name) / "constraints.json"


def save_constraints(name: str, text: str) -> None:
    """Persist a constraint profile (raw JSON text) for a study."""
    p = constraints_path(name)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(text, encoding="utf-8")


def load_constraints(name: str) -> str | None:
    """Return the persisted constraint profile text, or None if unset."""
    p = constraints_path(name)
    if p.exists():
        return p.read_text(encoding="utf-8")
    return None


def clear_constraints(name: str) -> None:
    """Remove a study's persisted constraint profile (explicit clear/reset)."""
    constraints_path(name).unlink(missing_ok=True)


def _status_path(name: str) -> Path:
    return study_dir(name) / "status.json"


def _read_status(name: str) -> dict:
    p = _status_path(name)
    if not p.exists():
        raise ValueError(f"study {name!r} not found")
    return json.loads(p.read_text())


def require_active(name: str) -> None:
    """Raise ValueError if the study is missing or archived."""
    st = _read_status(name)
    if st.get("archived"):
        raise ValueError(f"study {name!r} is archived")


def is_archived(name: str) -> bool:
    try:
        return bool(_read_status(name).get("archived"))
    except ValueError:
        return False


def _now() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


# --------------------------------------------------------------------------- #
# studies: create / load / archive / rename / list
# --------------------------------------------------------------------------- #


def create_study(name: str, spec: StudySpec) -> Path:
    d = study_dir(name)
    if (d / "spec.json").exists():
        raise ValueError(f"study {name!r} already exists")
    d.mkdir(parents=True, exist_ok=False)
    (d / "spec.json").write_text(json.dumps(spec_to_dict(spec), indent=2) + "\n")
    (d / "status.json").write_text(
        json.dumps({"archived": False, "archived_at": None, "created_at": _now()}) + "\n"
    )
    return d


def load_spec(name: str) -> StudySpec:
    p = study_dir(name) / "spec.json"
    if not p.exists():
        raise ValueError(f"study {name!r} not found")
    return spec_from_dict(json.loads(p.read_text()))


def archive_study(name: str) -> None:
    _read_status(name)  # raises ValueError if missing
    st = _read_status(name)
    if st.get("archived"):
        raise ValueError(f"study {name!r} is already archived")
    st["archived"] = True
    st["archived_at"] = _now()
    _status_path(name).write_text(json.dumps(st) + "\n")


def rename_study(old: str, new: str) -> None:
    _validate_name(old)
    _validate_name(new)
    src = study_dir(old)
    if not (src / "spec.json").exists():
        raise ValueError(f"study {old!r} not found")
    dst = study_dir(new)
    if (dst / "spec.json").exists():
        raise ValueError(f"study {new!r} already exists")
    src.rename(dst)


def delete_study(name: str) -> None:
    """Permanently remove a study: spec, status, runs, iterations — everything.

    Archive hides a study from the default study list and blocks writes;
    delete is the irreversible cleanup path (Chris, 2026-12-15)."""
    _validate_name(name)
    d = study_dir(name)
    if not (d / "spec.json").exists():
        raise ValueError(f"study {name!r} not found")
    shutil.rmtree(d)


@dataclass(frozen=True)
class StudySummary:
    name: str
    archived: bool
    n_runs: int  # effective runs with response data (training-eligible)
    n_failed: int  # effective runs without response data, status=failed
    n_pending: int  # effective runs without response data, status=pending
    n_iterations: int
    n_ingests: int = 0  # successful ingest_csv calls (P2 loop strip)


def list_studies() -> list[StudySummary]:
    root = studies_root()
    if not root.exists():
        return []
    out: list[StudySummary] = []
    for d in sorted(root.iterdir()):
        if not (d / "spec.json").exists():
            continue
        name = d.name
        st = (
            json.loads((d / "status.json").read_text())
            if (d / "status.json").exists()
            else {"archived": False}
        )
        eff = effective_runs(name)
        out.append(
            StudySummary(
                name=name,
                archived=bool(st.get("archived", False)),
                n_runs=sum(1 for r in eff if r.has_response_data()),
                n_failed=sum(1 for r in eff if not r.has_response_data() and r.status == "failed"),
                n_pending=sum(
                    1 for r in eff if not r.has_response_data() and r.status == "pending"
                ),
                n_iterations=len(iterations(name)),
                n_ingests=int(st.get("ingests", 0)),
            )
        )
    return out


# --------------------------------------------------------------------------- #
# runs: append / effective / training / ingest
# --------------------------------------------------------------------------- #


def _run_line(run: Run, source: str) -> str:
    return json.dumps(
        {
            "run_id": run.run_id,
            "values": run.values,
            "responses": run.responses,
            "status": run.status,
            "ingested_at": _now(),
            "source": source,
        }
    )


def append_runs(name: str, runs, source: str = "") -> None:
    """Validate runs against the study spec and append them to runs.jsonl."""
    require_active(name)
    spec = load_spec(name)
    lines = []
    for run in runs:
        run = enrich_run(spec, run)
        validate_run(spec, run)
        lines.append(_run_line(run, source))
    if lines:
        with open(study_dir(name) / "runs.jsonl", "a") as f:
            f.write("\n".join(lines) + "\n")


def effective_runs(name: str) -> tuple[Run, ...]:
    """Last-wins view of runs.jsonl, in first-appearance run-id order."""
    p = study_dir(name) / "runs.jsonl"
    if not p.exists():
        return ()
    order: list[str] = []
    latest: dict[str, Run] = {}
    for line in p.read_text().splitlines():
        if not line.strip():
            continue
        rec = json.loads(line)
        rid = rec["run_id"]
        if rid not in latest:
            order.append(rid)
        latest[rid] = Run(
            run_id=rid,
            values=rec["values"],
            responses=rec["responses"],
            status=rec["status"],
        )
    return tuple(latest[rid] for rid in order)


def training_runs(name: str) -> tuple[Run, ...]:
    """Effective runs eligible for model fitting (FR-10: failed excluded)."""
    return tuple(r for r in effective_runs(name) if r.has_response_data() and r.status != "failed")


@dataclass(frozen=True)
class IngestSummary:
    n_appended: int
    n_superseded: int  # appended run ids that replaced an existing effective run
    n_failed: int  # appended runs without response data


def _bump_ingest_counter(name: str) -> None:
    """P2 loop strip: count successful ingest_csv calls in status.json."""
    st = _read_status(name)  # raises ValueError if missing
    st["ingests"] = int(st.get("ingests", 0)) + 1
    (study_dir(name) / "status.json").write_text(json.dumps(st) + "\n")


def ingest_csv(name: str, path) -> IngestSummary:
    """Match a results CSV against the study by run id (FR-10).

    Predictor columns are used when present; otherwise predictors are looked up
    from the study history by run id (so a results file with only run_id +
    response columns works against pending candidates).  Missing response cells
    mark the run failed (retained in history, excluded from training).
    """
    require_active(name)
    p = Path(path)
    if not p.exists():
        raise ValueError(f"results file not found: {p}")
    df = pd.read_csv(p, dtype={"run_id": str}, keep_default_na=True)
    if "run_id" not in df.columns:
        raise ValueError("results CSV must include a 'run_id' column")
    spec = load_spec(name)
    has_formula = any(r.formula is not None for r in spec.responses)
    pnames = set(spec.predictor_names)
    pred_cols = [c for c in df.columns if c in pnames]
    hist = {r.run_id: r for r in effective_runs(name)}

    runs: list[Run] = []
    for _, row in df.iterrows():
        rid = str(row["run_id"])
        values: dict[str, float | str] = {}
        for cname in pred_cols:
            p_spec = spec.predictor(cname)
            v = row[cname]
            values[cname] = str(v) if isinstance(p_spec, CategoricalSpec) else float(v)
        prev = hist.get(rid)
        for pname in spec.predictor_names:
            if pname not in values and prev is not None and pname in prev.values:
                values[pname] = prev.values[pname]
        responses: dict[str, float | None] = {}
        for rname in spec.response_names:
            if rname in df.columns:
                v = row[rname]
                responses[rname] = None if pd.isna(v) else float(v)
            else:
                responses[rname] = None
        if "status" in df.columns:
            status = str(row["status"])
        else:
            status = "completed" if (has_formula or any(v is not None for v in responses.values())) else "failed"
        runs.append(Run(run_id=rid, values=values, responses=responses, status=status))

    runs = [enrich_run(spec, run) for run in runs]
    for run in runs:
        validate_run(spec, run)

    before = {r.run_id for r in effective_runs(name)}
    with open(study_dir(name) / "runs.jsonl", "a") as f:
        for run in runs:
            f.write(_run_line(run, f"ingest:{p.name}") + "\n")
    _bump_ingest_counter(name)
    return IngestSummary(
        n_appended=len(runs),
        n_superseded=sum(1 for run in runs if run.run_id in before),
        n_failed=sum(1 for run in runs if not run.has_response_data()),
    )


def seed_csv(name: str, path, id_prefix: str = "s") -> IngestSummary:
    """Load an initial dataset (seed data) into a study.

    Unlike :func:`ingest_csv` (which matches results against pending candidates
    by run id), seed data is *new* initial data: every CSV row becomes a run.
    The ``run_id`` column is optional — when absent, ids are generated as
    ``{id_prefix}00000``… in file order; when present, they are used verbatim
    (so re-seeding with known ids supersedes those runs).  All predictor columns
    must be present and in bounds; extra columns are ignored.  Every row is
    validated against the spec before anything is written (atomic).
    """
    require_active(name)
    p = Path(path)
    if not p.exists():
        raise ValueError(f"seed file not found: {p}")
    df = pd.read_csv(p, keep_default_na=True)
    spec = load_spec(name)
    has_formula = any(r.formula is not None for r in spec.responses)
    missing = [c for c in spec.predictor_names if c not in df.columns]
    if missing:
        raise ValueError(f"seed CSV is missing predictor column(s): {missing}")

    runs: list[Run] = []
    for i, (_, row) in enumerate(df.iterrows()):
        rid = str(row["run_id"]) if "run_id" in df.columns else f"{id_prefix}{i:05d}"
        values: dict[str, float | str] = {}
        for cname in spec.predictor_names:
            p_spec = spec.predictor(cname)
            v = row[cname]
            values[cname] = str(v) if isinstance(p_spec, CategoricalSpec) else float(v)
        responses: dict[str, float | None] = {}
        for rname in spec.response_names:
            if rname in df.columns:
                v = row[rname]
                responses[rname] = None if pd.isna(v) else float(v)
            else:
                responses[rname] = None
        status = "completed" if (has_formula or any(v is not None for v in responses.values())) else "failed"
        runs.append(Run(run_id=rid, values=values, responses=responses, status=status))

    runs = [enrich_run(spec, run) for run in runs]
    for run in runs:
        validate_run(spec, run)

    before = {r.run_id for r in effective_runs(name)}
    with open(study_dir(name) / "runs.jsonl", "a") as f:
        for run in runs:
            f.write(_run_line(run, f"seed:{p.name}") + "\n")
    return IngestSummary(
        n_appended=len(runs),
        n_superseded=sum(1 for run in runs if run.run_id in before),
        n_failed=sum(1 for run in runs if not run.has_response_data()),
    )


# --------------------------------------------------------------------------- #
# iterations (audit trail, NFR-4 / FR-12)
# --------------------------------------------------------------------------- #


def append_iteration(name: str, record: dict) -> None:
    require_active(name)
    with open(study_dir(name) / "iterations.jsonl", "a") as f:
        f.write(json.dumps(record, sort_keys=True, default=str) + "\n")


def iterations(name: str) -> list[dict]:
    _read_status(name)  # raises ValueError "not found" for missing studies
    p = study_dir(name) / "iterations.jsonl"
    if not p.exists():
        return []
    return [json.loads(line) for line in p.read_text().splitlines() if line.strip()]


def last_theta(name: str) -> dict[str, list[float]] | None:
    """Response -> theta map from the most recent iteration record carrying one.

    Robust scan (newest first): records without a "theta" key are skipped, so
    warm-start survives schema evolution and hand-edited audit trails. Returns
    None when no iteration has ever recorded theta (cold start).
    """
    for rec in reversed(iterations(name)):
        theta = rec.get("theta")
        if isinstance(theta, dict) and theta:
            return {str(k): [float(v) for v in vals] for k, vals in theta.items()}
    return None


# --------------------------------------------------------------------------- #
# helpers
# --------------------------------------------------------------------------- #


def config_hash(payload: dict) -> str:
    """Stable sha256 over a canonical-JSON config payload (FR-12)."""
    return hashlib.sha256(json.dumps(payload, sort_keys=True, default=str).encode()).hexdigest()


# --------------------------------------------------------------------------- #
# export (NFR-3: no lock-in — full study export as CSV/JSON)
# --------------------------------------------------------------------------- #


def export_bundle(name: str) -> dict:
    """Lossless JSON bundle of a whole study: spec + effective runs + iterations.

    Runs are the *effective* (last-wins) view — the study's current truth,
    not the raw append-only log. Raises ValueError for missing studies.
    """
    from formulab import __version__  # lazy: avoids an import cycle at module load

    spec = load_spec(name)  # raises ValueError "not found" for missing studies
    st = _read_status(name)
    return {
        "study": name,
        "formulab_version": __version__,
        "exported_at": _now(),
        "archived": bool(st.get("archived", False)),
        "spec": spec_to_dict(spec),
        "runs": [
            {"run_id": r.run_id, "values": r.values, "responses": r.responses, "status": r.status}
            for r in effective_runs(name)
        ],
        "iterations": iterations(name),
    }


def export_runs_frame(name: str) -> pd.DataFrame:
    """Flat CSV-ready runs table: run_id, status, predictors, responses.

    Column order: run_id, status, then predictors in spec order, then
    responses in spec order. This shape round-trips through ``ingest_csv``.
    """
    spec = load_spec(name)
    pnames = list(spec.predictor_names)
    rnames = list(spec.response_names)
    rows = []
    for r in effective_runs(name):
        row: dict = {"run_id": r.run_id, "status": r.status}
        for pn in pnames:
            row[pn] = r.values.get(pn)
        for rn in rnames:
            row[rn] = r.responses.get(rn)
        rows.append(row)
    return pd.DataFrame(rows, columns=["run_id", "status", *pnames, *rnames])
