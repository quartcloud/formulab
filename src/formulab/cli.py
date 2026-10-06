"""Command-line interface: formulab optimize."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

from formulab.candidates import generate_candidates
from formulab.dataset import Dataset
from formulab.encoding import Encoding
from formulab.io import load_runs
from formulab.model import fit_response_models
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
    models = fit_response_models(data)

    cands = generate_candidates(
        spec, ds, models, n=args.n, seed=args.seed, target=args.target, encoding=enc
    )

    rows = []
    for c in cands:
        row = {"run_id": c.run_id, "kind": c.kind, "score": round(c.score, 6)}
        row.update({name: value for name, value in c.values.items()})
        for rname, (mean, std) in c.predicted.items():
            row[f"{rname}_mean"] = round(mean, 6)
            row[f"{rname}_std"] = round(std, 6)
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
