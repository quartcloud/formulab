"""Command-line interface: formulab optimize."""

from __future__ import annotations

import argparse
import dataclasses
import json
import sys
from pathlib import Path

import pandas as pd

from formulab.candidates import generate_candidates
from formulab.constraints import ConstraintProfile
from formulab.dataset import Dataset
from formulab.encoding import Encoding
from formulab.io import load_runs
from formulab.model import (
    EnsembleModel,
    fit_ensemble_response_models,
    fit_response_models,
)
from formulab.spec import CategoricalSpec, PredictorSpec, ResponseSpec, StudySpec, SumGroup


def spec_from_dict(d: dict) -> StudySpec:
    predictors = []
    for p in d["predictors"]:
        if "levels" in p:
            predictors.append(
                CategoricalSpec(name=p["name"], levels=tuple(p["levels"]), ordered=bool(p.get("ordered", False)))
            )
        else:
            predictors.append(PredictorSpec(name=p["name"], min=float(p.get("min", 0.0)), max=float(p["max"]), units=p.get("units", "")))
    responses = tuple(
        ResponseSpec(
            name=r["name"],
            direction=r.get("direction", "maximize"),
            role=r.get("role", "optimize"),
            weight=float(r.get("weight", 1.0)),
            target=r.get("target"),
            band=r.get("band"),
            units=r.get("units", ""),
        )
        for r in d["responses"]
    )
    groups = tuple(
        SumGroup(name=g["name"], members=tuple(g["members"]), cap=float(g["cap"]))
        for g in d.get("sum_groups", ())
    )
    return StudySpec(name=d.get("name", "study"), predictors=tuple(predictors), responses=responses, sum_groups=groups)


def cmd_optimize(args: argparse.Namespace) -> int:
    spec = spec_from_dict(json.loads(Path(args.spec).read_text()))

    ds = Dataset(spec)
    for run in load_runs(spec, args.data):
        ds.add_run(run)

    enc = Encoding(spec)
    train = ds.training_frame()
    data = {}
    for rname in spec.response_names:
        y = train[rname]
        keep = y.notna()
        rows = train.loc[keep, spec.predictor_names].to_dict("records")
        X = enc.encode_batch(rows)
        if len(X):
            data[rname] = (X, y[keep].to_numpy(dtype=float))
    if args.model == "gp":
        models = fit_response_models(data, n_jobs=-1, random_state=args.seed)
    elif args.model == "ensemble":
        models = fit_ensemble_response_models(data, n_jobs=-1, random_state=args.seed)
    else:  # ensemble+rf
        models = fit_ensemble_response_models(
            data, include_rf=True, n_jobs=-1, random_state=args.seed
        )

    profile = None
    if args.constraints:
        cd = json.loads(args.constraints)
        profile = ConstraintProfile(
            name=cd.get("name", "cli"),
            predictor_min={k: float(v) for k, v in cd.get("predictor_min", {}).items()},
            predictor_max={k: float(v) for k, v in cd.get("predictor_max", {}).items()},
            group_max={k: float(v) for k, v in cd.get("group_max", {}).items()},
            response_min={k: float(v) for k, v in cd.get("response_min", {}).items()},
            response_max={k: float(v) for k, v in cd.get("response_max", {}).items()},
        )

    weights = None
    if args.weights:
        weights = {}
        for part in args.weights.split(","):
            name, _, w = part.partition("=")
            if not _ or not name.strip():
                raise ValueError(f"bad --weights entry {part!r} (expected name=value)")
            weights[name.strip()] = float(w)

    rounding = None
    if args.rounding:
        rounding = {k: float(v) for k, v in json.loads(args.rounding).items()}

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
        spec, ds, models, n=args.n, seed=args.seed, target=args.target, encoding=enc,
        n_explore=args.n_explore, rounding_increments=rounding, profile=profile,
    )

    # Ensemble modes report per-member predictions side by side (M3): one
    # {response}_mean__{family} / {response}_std__{family} column pair per
    # member. gp mode keeps the M2 schema unchanged.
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
    out = pd.DataFrame(rows)
    out.to_csv(args.out, index=False)

    print(f"study: {spec.name}  runs: {len(ds.runs)}  candidates: {len(cands)}")
    for rname in spec.response_names:
        m = models[rname].cv_report()
        if not pd.isna(m["r2"]):
            print(f"  cv R² {rname}: {m['r2']:.3f}")
    print(f"wrote {args.out}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="formulab", description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    opt = sub.add_parser("optimize", help="generate optimal candidate formulas")
    opt.add_argument("--spec", required=True, help="study spec JSON path")
    opt.add_argument("--data", required=True, help="runs CSV path (run_id + predictors + responses)")
    opt.add_argument("--n", type=int, default=3, help="number of candidates")
    opt.add_argument("--seed", type=int, default=0)
    opt.add_argument("--target", default=None, help="objective response name (default: first optimize-role response)")
    opt.add_argument("--n-explore", type=int, default=0, help="number of exploratory (uncertainty-driven) candidates")
    opt.add_argument("--weights", default=None, help="comma-separated name=value response weight overrides for multi-objective scoring")
    opt.add_argument("--constraints", default=None, help="JSON constraint profile: {name, predictor_min/max, group_max, response_min/max}")
    opt.add_argument("--rounding", default=None, help="JSON dict of predictor -> practical increment for lab rounding")
    opt.add_argument("--model", choices=("gp", "ensemble", "ensemble+rf"), default="gp",
                     help="surrogate model: gp (default, single Matern-5/2 GP per response), "
                          "ensemble (Matern-5/2 + Matern-3/2 + RBF kernel ensemble), "
                          "ensemble+rf (kernel ensemble + random-forest second opinion)")
    opt.add_argument("--out", required=True, help="output CSV path for candidates")
    opt.set_defaults(func=cmd_optimize)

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
