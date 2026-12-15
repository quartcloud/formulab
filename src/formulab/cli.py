"""Command-line interface: formulab optimize / study / results."""

from __future__ import annotations

import argparse
import dataclasses
import json
import sys
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pandas as pd

from formulab import store
from formulab.candidates import generate_candidates
from formulab.constraints import ConstraintProfile
from formulab.convergence import convergence_report
from formulab.dataset import Dataset, Run
from formulab.encoding import Encoding
from formulab.io import load_runs
from formulab.model import (
    EnsembleModel,
    FormulaModel,
    SurrogateModel,
    fit_ensemble_response_models,
    fit_response_models,
)
from formulab.spec import CategoricalSpec, spec_from_dict, spec_to_dict

# Re-exported for benchmarks.py (historical import path).
__all__ = ["build_parser", "main", "spec_from_dict"]


def _parse_weights(weights_arg: str | None) -> dict[str, float] | None:
    if not weights_arg:
        return None
    weights: dict[str, float] = {}
    for part in weights_arg.split(","):
        name, _, w = part.partition("=")
        if not _ or not name.strip():
            raise ValueError(f"bad --weights entry {part!r} (expected name=value)")
        weights[name.strip()] = float(w)
    return weights


def _parse_constraints(constraints_arg: str | None) -> ConstraintProfile | None:
    if not constraints_arg:
        return None
    cd = json.loads(constraints_arg)
    return ConstraintProfile(
        name=cd.get("name", "cli"),
        predictor_min={k: float(v) for k, v in cd.get("predictor_min", {}).items()},
        predictor_max={k: float(v) for k, v in cd.get("predictor_max", {}).items()},
        group_max={k: float(v) for k, v in cd.get("group_max", {}).items()},
        response_min={k: float(v) for k, v in cd.get("response_min", {}).items()},
        response_max={k: float(v) for k, v in cd.get("response_max", {}).items()},
    )


def _parse_rounding(rounding_arg: str | None) -> dict[str, float] | None:
    if not rounding_arg:
        return None
    return {k: float(v) for k, v in json.loads(rounding_arg).items()}


def _optimize_core(
    spec,
    runs,
    *,
    model: str,
    seed: int,
    n: int,
    n_explore: int,
    target: str | None,
    weights: dict[str, float] | None,
    profile: ConstraintProfile | None,
    rounding: dict[str, float] | None,
    sparsity_budget: int | None = None,
    sparsity_explore: bool | None = None,
    run_id_prefix: str = "",
    theta0: dict[str, list[float]] | None = None,
):
    """Fit surrogates on ``runs`` and generate the candidate batch.

    Shared by the stateless ``optimize --spec/--data`` path and the persisted
    ``optimize --study`` path.  Returns (spec, dataset, encoding, models,
    candidates); ``spec`` may be weights-adjusted and/or sparsity-overridden.
    """
    if sparsity_budget is not None or sparsity_explore is not None:
        # dataclasses.replace re-runs StudySpec validation (budget >= 1 and
        # joint feasibility of the cardinality groups) on the overridden spec.
        spec = dataclasses.replace(
            spec,
            sparsity_budget=spec.sparsity_budget if sparsity_budget is None else sparsity_budget,
            sparsity_explore=spec.sparsity_explore if sparsity_explore is None else sparsity_explore,
        )

    ds = Dataset(spec)
    for run in runs:
        ds.add_run(run)

    enc = Encoding(spec)
    train = ds.training_frame()
    data = {}
    formula_models: dict[str, FormulaModel] = {}
    for rname in spec.response_names:
        formula = spec.response(rname).formula
        if formula is not None:
            # Computed/deterministic response: exact by construction, so it
            # never goes through GP/ensemble fitting — a FormulaModel is
            # built directly from whatever rows have known predictor values.
            rows = train.loc[:, spec.predictor_names].to_dict("records")
            X = enc.encode_batch(rows)
            formula_models[rname] = FormulaModel(rname, X, formula, enc.columns)
            continue
        y = train[rname]
        keep = y.notna()
        rows = train.loc[keep, spec.predictor_names].to_dict("records")
        X = enc.encode_batch(rows)
        if len(X):
            data[rname] = (X, y[keep].to_numpy(dtype=float))
    if model == "gp":
        # Phase 4.5 warm-start: seed each GP's initial theta from the previous
        # iteration's fitted hyperparameters (ResponseModel length-guards it).
        models = fit_response_models(
            data,
            n_jobs=-1,
            random_state=seed,
            theta0={k: np.asarray(v, dtype=float) for k, v in theta0.items()} if theta0 else None,
        )
    elif model == "ensemble":
        models = fit_ensemble_response_models(data, n_jobs=-1, random_state=seed)
    else:  # ensemble+rf
        models = fit_ensemble_response_models(data, include_rf=True, n_jobs=-1, random_state=seed)
    models: dict[str, SurrogateModel] = {**models, **formula_models}

    if weights is not None:
        known = set(spec.response_names)
        unknown = set(weights) - known
        if unknown:
            raise ValueError(f"unknown response(s) in --weights: {sorted(unknown)}")
        spec = dataclasses.replace(
            spec,
            responses=tuple(
                dataclasses.replace(r, weight=weights[r.name]) if r.name in weights else r
                for r in spec.responses
            ),
        )

    cands = generate_candidates(
        spec,
        ds,
        models,
        n=n,
        seed=seed,
        target=target,
        encoding=enc,
        n_explore=n_explore,
        rounding_increments=rounding,
        profile=profile,
        run_id_prefix=run_id_prefix,
    )
    return spec, ds, enc, models, cands


def _candidates_frame(cands, models, enc) -> pd.DataFrame:
    """Candidate batch as a DataFrame.  Ensemble modes report per-member
    predictions side by side (M3): one {response}_mean__{family} /
    {response}_std__{family} column pair per member.  gp mode keeps the M2
    schema unchanged."""
    member_preds: dict[str, dict[str, tuple]] = {}
    if cands and any(isinstance(m, EnsembleModel) for m in models.values()):
        X_cand = enc.encode_batch([c.values for c in cands])
        for rname, m in models.items():
            if isinstance(m, EnsembleModel):
                member_preds[rname] = {
                    member.family: member.predict(X_cand) for member in m.members
                }

    rows = []
    for i, c in enumerate(cands):
        row = {"run_id": c.run_id, "kind": c.kind, "score": round(c.score, 6)}
        row.update({name: value for name, value in c.values.items()})
        for rname, (mean, std) in c.predicted.items():
            row[f"{rname}_mean"] = round(mean, 6)
            row[f"{rname}_std"] = round(std, 6)
        for rname, per_family in member_preds.items():
            for family, (mean, std) in per_family.items():
                row[f"{rname}_mean__{family}"] = round(float(mean[i]), 6)
                row[f"{rname}_std__{family}"] = round(float(std[i]), 6)
        rows.append(row)
    return pd.DataFrame(rows)


def _fmt_signals(signals: dict) -> str:
    if not signals:
        return "—"
    return ", ".join(f"{k}={v:.4g}" for k, v in signals.items())


def _best_observed(spec, train: pd.DataFrame) -> dict[str, float]:
    """Direction-aware best observed value per optimize-role response."""
    out: dict[str, float] = {}
    for r in spec.responses:
        if r.role != "optimize":
            continue
        vals = train[r.name].dropna()
        if vals.empty:
            continue
        if r.direction == "maximize":
            out[r.name] = float(vals.max())
        elif r.direction == "minimize":
            out[r.name] = float(vals.min())
        else:  # target: best observed = closest to target
            t = float(r.target) if r.target is not None else 0.0
            out[r.name] = float(vals.iloc[(vals - t).abs().argmin()])
    return out


def _batch_signals(spec, cands, best_obs: dict) -> tuple[dict[str, float], dict[str, float]]:
    """(predicted_improvement, interval_width) per optimize-role response.

    predicted_improvement is direction-aware and positive when the batch predicts
    room beyond the current best observed value.  interval_width is the predicted
    std at the anchor candidate (first optimal pick, else the first candidate).
    """
    pred_imp: dict[str, float] = {}
    width: dict[str, float] = {}
    if not cands:
        return pred_imp, width
    anchor = next((c for c in cands if c.kind == "optimal"), cands[0])
    for r in spec.responses:
        if r.role != "optimize":
            continue
        means = [c.predicted[r.name][0] for c in cands]
        if r.direction == "maximize":
            best_pred = max(means)
        elif r.direction == "minimize":
            best_pred = min(means)
        else:  # target
            t = float(r.target) if r.target is not None else 0.0
            best_pred = min(means, key=lambda v: abs(v - t))
        obs = best_obs.get(r.name)
        if obs is not None:
            if r.direction == "maximize":
                pred_imp[r.name] = best_pred - obs
            elif r.direction == "minimize":
                pred_imp[r.name] = obs - best_pred
            else:
                t = float(r.target) if r.target is not None else 0.0
                pred_imp[r.name] = abs(obs - t) - abs(best_pred - t)
        width[r.name] = float(anchor.predicted[r.name][1])
    return pred_imp, width


def _print_cv(models) -> None:
    for rname in models:
        m = models[rname].cv_report()
        if not pd.isna(m["r2"]):
            print(f"  cv R² {rname}: {m['r2']:.3f}")


def cmd_optimize(args: argparse.Namespace) -> int:
    if args.study:
        if args.spec or args.data:
            raise ValueError("--study is mutually exclusive with --spec/--data")
        return _cmd_optimize_study(args)
    if not args.spec or not args.data:
        raise ValueError("--spec and --data are required (or use --study NAME)")

    spec = spec_from_dict(json.loads(Path(args.spec).read_text()))
    runs = list(load_runs(spec, args.data))
    spec, ds, enc, models, cands = _optimize_core(
        spec,
        runs,
        model=args.model,
        seed=args.seed,
        n=args.n,
        n_explore=args.n_explore,
        target=args.target,
        weights=_parse_weights(args.weights),
        profile=_parse_constraints(args.constraints),
        rounding=_parse_rounding(args.rounding),
        sparsity_budget=args.sparsity_budget,
        sparsity_explore=args.sparsity_explore,
    )
    _candidates_frame(cands, models, enc).to_csv(args.out, index=False)

    print(f"study: {spec.name}  runs: {len(ds.runs)}  candidates: {len(cands)}")
    _print_cv(models)
    print(f"wrote {args.out}")
    return 0


def _cmd_optimize_study(args: argparse.Namespace) -> int:
    name = args.study
    store.require_active(name)  # ValueError: not found / archived
    spec = store.load_spec(name)
    runs = store.training_runs(name)
    if not runs:
        raise ValueError(f"study {name!r} has no completed runs; ingest results first")

    weights = _parse_weights(args.weights)
    iteration = len(store.iterations(name)) + 1
    run_id_prefix = f"it{iteration:03d}-"
    spec, ds, enc, models, cands = _optimize_core(
        spec,
        runs,
        model=args.model,
        seed=args.seed,
        n=args.n,
        n_explore=args.n_explore,
        target=args.target,
        weights=weights,
        profile=_parse_constraints(args.constraints),
        rounding=_parse_rounding(args.rounding),
        sparsity_budget=args.sparsity_budget,
        sparsity_explore=args.sparsity_explore,
        run_id_prefix=run_id_prefix,
        theta0=None if getattr(args, "no_warm_start", False) else store.last_theta(name),
    )
    _candidates_frame(cands, models, enc).to_csv(args.out, index=False)

    # Audit trail (NFR-4 / FR-12): pending candidate runs + iteration record.
    store.append_runs(
        name,
        [
            Run(
                run_id=c.run_id,
                values=dict(c.values),
                responses={r: None for r in spec.response_names},
                status="pending",
            )
            for c in cands
        ],
        source=f"optimize:iteration-{iteration}",
    )
    best_obs = _best_observed(spec, ds.training_frame())
    pred_imp, width = _batch_signals(spec, cands, best_obs)
    # Audit trail always records the fitted theta (FR-12), even with
    # --no-warm-start: it is the value a later warm-started run would seed.
    theta_map = (
        {name: [float(v) for v in np.asarray(m.theta)] for name, m in models.items()}
        if all(hasattr(m, "theta") for m in models.values())
        else None
    )
    # Model-performance visibility (M5): per-response CV R2 of the fitted
    # surrogates. cv_report() is cached per model instance, so this is free
    # even though the CLI also prints it later. NaN (fewer than 4 training
    # rows) is stored as None for JSON cleanliness.
    cv_map: dict[str, float | None] = {}
    for _name, _m in models.items():
        _r2 = _m.cv_report()["r2"]
        cv_map[_name] = None if pd.isna(_r2) else float(_r2)
    store.append_iteration(
        name,
        {
            "iteration": iteration,
            "timestamp": datetime.now(UTC).isoformat(timespec="seconds"),
            "version": _version(),
            "config_hash": store.config_hash(
                {
                    "spec": spec_to_dict(spec),
                    "model": args.model,
                    "weights": weights,
                    "constraints": args.constraints,
                    "rounding": args.rounding,
                    "n": args.n,
                    "n_explore": args.n_explore,
                    "target": args.target,
                }
            ),
            "seed": args.seed,
            "model": args.model,
            "theta": theta_map,
            "cv_r2": cv_map,
            "n_runs": len(ds.training_frame()),
            "best_observed": best_obs,
            "predicted_improvement": pred_imp,
            "interval_width": width,
            "candidates": [
                {
                    "run_id": c.run_id,
                    "kind": c.kind,
                    "score": round(c.score, 6),
                    "values": dict(c.values),
                    "predicted": {
                        r: [round(float(m), 6), round(float(s), 6)]
                        for r, (m, s) in c.predicted.items()
                    },
                }
                for c in cands
            ],
        },
    )

    rep = convergence_report(store.iterations(name))
    print(f"study: {name}  runs: {len(ds.runs)}  candidates: {len(cands)}")
    _print_cv(models)
    print(
        f"convergence: best observed {_fmt_signals(best_obs)} | "
        f"predicted improvement {_fmt_signals(pred_imp)} | "
        f"interval width {_fmt_signals(width)} | "
        f"stable: {'yes' if rep.stable else 'no'} (streak {rep.stable_for})"
    )
    print(f"wrote {args.out}")
    return 0


def _version() -> str:
    from formulab import __version__

    return __version__


# --------------------------------------------------------------------------- #
# study management
# --------------------------------------------------------------------------- #


def cmd_study_create(args: argparse.Namespace) -> int:
    spec = spec_from_dict(json.loads(Path(args.spec).read_text()))
    path = store.create_study(args.name, spec)
    print(f"created study {args.name!r} at {path}")
    return 0


def cmd_study_list(args: argparse.Namespace) -> int:
    summaries = store.list_studies()
    if not summaries:
        print("no studies")
        return 0
    for s in summaries:
        status = "archived" if s.archived else "active"
        print(
            f"{s.name}  {status}  runs={s.n_runs} failed={s.n_failed} "
            f"pending={s.n_pending} iterations={s.n_iterations}"
        )
    return 0


def cmd_study_show(args: argparse.Namespace) -> int:
    name = args.name
    spec = store.load_spec(name)  # ValueError: not found
    archived = store.is_archived(name)
    print(f"study: {name} ({'archived' if archived else 'active'})")
    for p in spec.predictors:
        if isinstance(p, CategoricalSpec):
            print(f"  predictor {p.name}: levels={list(p.levels)} ordered={p.ordered}")
        else:
            print(f"  predictor {p.name}: [{p.min} .. {p.max}] {p.units}".rstrip())
    for r in spec.responses:
        print(f"  response {r.name}: {r.direction} ({r.role})")
    eff = store.effective_runs(name)
    n_completed = sum(1 for run in eff if run.has_response_data() and run.status != "failed")
    n_failed = sum(1 for run in eff if run.status == "failed")
    n_pending = sum(1 for run in eff if run.status == "pending")
    print(f"runs: {n_completed} completed, {n_failed} failed, {n_pending} pending")
    recs = store.iterations(name)
    rep = convergence_report(recs)
    print(f"iterations: {rep.n_iterations}")
    if rep.n_iterations:
        print(
            f"convergence: best observed {_fmt_signals(rep.best_observed)} | "
            f"predicted improvement {_fmt_signals(rep.predicted_improvement)} | "
            f"interval width {_fmt_signals(rep.interval_width)} | "
            f"stable: {'yes' if rep.stable else 'no'} (streak {rep.stable_for})"
        )
    return 0


def cmd_study_archive(args: argparse.Namespace) -> int:
    store.archive_study(args.name)
    print(f"archived study {args.name!r}")
    return 0


def cmd_study_rename(args: argparse.Namespace) -> int:
    store.rename_study(args.old, args.new)
    print(f"renamed study {args.old!r} -> {args.new!r}")
    return 0


def cmd_study_delete(args: argparse.Namespace) -> int:
    store.delete_study(args.name)
    print(f"deleted study {args.name!r}")
    return 0


def cmd_study_export(args: argparse.Namespace) -> int:
    out = Path(args.out)
    if out.parent and not out.parent.exists():
        out.parent.mkdir(parents=True, exist_ok=True)
    if args.format == "json":
        bundle = store.export_bundle(args.name)
        out.write_text(json.dumps(bundle, indent=2, sort_keys=True, default=str) + "\n")
    else:
        frame = store.export_runs_frame(args.name)
        frame.to_csv(out, index=False)
    print(f"exported study {args.name!r} ({args.format}) -> {out}")
    return 0


def cmd_results_ingest(args: argparse.Namespace) -> int:
    summary = store.ingest_csv(args.name, args.file)
    print(
        f"ingested {summary.n_appended} run(s): "
        f"{summary.n_superseded} superseded existing, {summary.n_failed} failed "
        f"(failed runs are kept in history, excluded from training)"
    )
    return 0


# --------------------------------------------------------------------------- #
# parser
# --------------------------------------------------------------------------- #


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="formulab", description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    opt = sub.add_parser("optimize", help="generate optimal candidate formulas")
    opt.add_argument("--spec", default=None, help="study spec JSON path (stateless mode)")
    opt.add_argument(
        "--data",
        default=None,
        help="runs CSV path (run_id + predictors + responses; stateless mode)",
    )
    opt.add_argument(
        "--study",
        default=None,
        help="study name in the store (uses stored spec + runs; mutually exclusive with --spec/--data)",
    )
    opt.add_argument("--n", type=int, default=3, help="number of candidates")
    opt.add_argument("--seed", type=int, default=0)
    opt.add_argument(
        "--target",
        default=None,
        help="objective response name (default: first optimize-role response)",
    )
    opt.add_argument(
        "--n-explore",
        type=int,
        default=0,
        help="number of exploratory (uncertainty-driven) candidates",
    )
    opt.add_argument(
        "--weights",
        default=None,
        help="comma-separated name=value response weight overrides for multi-objective scoring",
    )
    opt.add_argument(
        "--constraints",
        default=None,
        help="JSON constraint profile: {name, predictor_min/max, group_max, response_min/max}",
    )
    opt.add_argument(
        "--rounding",
        default=None,
        help="JSON dict of predictor -> practical increment for lab rounding",
    )
    opt.add_argument(
        "--sparsity-budget",
        type=int,
        default=None,
        help="override the study's sparsity budget: at most N active predictors per proposal",
    )
    opt.add_argument(
        "--sparsity-explore",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="override whether exploratory candidates honor the sparsity budget; "
        "default follows the study's sparsity setting (--no-sparsity-explore forces dense explore)",
    )
    opt.add_argument(
        "--model",
        choices=("gp", "ensemble", "ensemble+rf"),
        default="gp",
        help="surrogate model: gp (default, single Matern-5/2 GP per response), "
        "ensemble (Matern-5/2 + Matern-3/2 + RBF kernel ensemble), "
        "ensemble+rf (kernel ensemble + random-forest second opinion)",
    )
    opt.add_argument(
        "--no-warm-start",
        action="store_true",
        help="do not seed GP kernel theta from the previous iteration's fitted hyperparameters",
    )
    opt.add_argument("--out", required=True, help="output CSV path for candidates")
    opt.set_defaults(func=cmd_optimize)

    study_p = sub.add_parser(
        "study", help="manage studies (create/list/show/archive/rename/delete/export)")
    study_sub = study_p.add_subparsers(dest="study_command", required=True)

    c = study_sub.add_parser("create", help="create a study from a spec JSON file")
    c.add_argument("name", help="study name (identifier; no path separators)")
    c.add_argument("--spec", required=True, help="study spec JSON path")
    c.set_defaults(func=cmd_study_create)

    l = study_sub.add_parser("list", help="list studies")
    l.set_defaults(func=cmd_study_list)

    s = study_sub.add_parser("show", help="show a study's spec, runs and convergence signals")
    s.add_argument("name")
    s.set_defaults(func=cmd_study_show)

    a = study_sub.add_parser("archive", help="archive a study (blocks further writes)")
    a.add_argument("name")
    a.set_defaults(func=cmd_study_archive)

    rn = study_sub.add_parser("rename", help="rename a study")
    rn.add_argument("old")
    rn.add_argument("new")
    rn.set_defaults(func=cmd_study_rename)

    dl = study_sub.add_parser("delete", help="permanently delete a study (irreversible)")
    dl.add_argument("name")
    dl.set_defaults(func=cmd_study_delete)

    ex = study_sub.add_parser("export", help="export a study (NFR-3: CSV/JSON, no lock-in)")
    ex.add_argument("name", help="study name")
    ex.add_argument(
        "--format",
        choices=["json", "csv"],
        default="json",
        help="json = lossless bundle (spec + runs + iterations); csv = flat runs table",
    )
    ex.add_argument("--out", required=True, help="output file path")
    ex.set_defaults(func=cmd_study_export)

    res_p = sub.add_parser("results", help="ingest lab results into a study")
    res_sub = res_p.add_subparsers(dest="results_command", required=True)

    ing = res_sub.add_parser("ingest", help="match a results CSV against a study by run id")
    ing.add_argument("name", help="study name")
    ing.add_argument(
        "--file", required=True, help="results CSV path (run_id + responses; predictors optional)"
    )
    ing.set_defaults(func=cmd_results_ingest)

    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        return args.func(args)
    except (ValueError, KeyError, RuntimeError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
