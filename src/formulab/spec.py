"""Study specifications: predictors, responses, bounded-sum groups."""

from __future__ import annotations

from dataclasses import dataclass, field

DIRECTIONS = ("maximize", "minimize", "target")
ROLES = ("optimize", "monitor")


@dataclass(frozen=True)
class PredictorSpec:
    name: str
    min: float
    max: float
    units: str = ""

    def __post_init__(self):
        if self.min >= self.max:
            raise ValueError(
                f"predictor {self.name!r}: min ({self.min}) must be below max ({self.max})"
            )


@dataclass(frozen=True)
class CategoricalSpec:
    """Predictor taking one of a fixed set of levels (e.g., supplier, equipment)."""

    name: str
    levels: tuple[str, ...] = ()
    ordered: bool = False  # True for ordinal levels (low/med/high -> 0..k-1)

    def __post_init__(self):
        if not self.levels:
            raise ValueError(f"categorical predictor {self.name!r} requires at least one level in 'levels'")
        dupes = {lv for lv in self.levels if self.levels.count(lv) > 1}
        if dupes:
            raise ValueError(
                f"categorical predictor {self.name!r}: duplicate levels {sorted(dupes)}"
            )


@dataclass(frozen=True)
class ResponseSpec:
    name: str
    direction: str = "maximize"  # maximize | minimize | target
    role: str = "optimize"  # optimize | monitor (fit + report, excluded from acquisition)
    weight: float = 1.0
    target: float | None = None
    band: float | None = None
    units: str = ""

    def __post_init__(self):
        if self.direction not in DIRECTIONS:
            raise ValueError(
                f"response {self.name!r}: unknown direction {self.direction!r} "
                f"(expected one of {DIRECTIONS})"
            )
        if self.role not in ROLES:
            raise ValueError(
                f"response {self.name!r}: unknown role {self.role!r} (expected one of {ROLES})"
            )


@dataclass(frozen=True)
class SumGroup:
    """Predictors whose values must sum to at most ``cap`` (bounded-sum group)."""

    name: str
    members: tuple[str, ...]
    cap: float


@dataclass(frozen=True)
class StudySpec:
    name: str
    predictors: tuple[PredictorSpec | CategoricalSpec, ...]
    responses: tuple[ResponseSpec, ...]
    sum_groups: tuple[SumGroup, ...] = field(default_factory=tuple)

    def __post_init__(self):
        if not self.predictors:
            raise ValueError("study requires at least one predictor")
        if not self.responses:
            raise ValueError("study requires at least one response")

        pnames = [p.name for p in self.predictors]
        dupes = {n for n in pnames if pnames.count(n) > 1}
        if dupes:
            raise ValueError(f"duplicate predictor names: {sorted(dupes)}")

        rnames = [r.name for r in self.responses]
        dupes = {n for n in rnames if rnames.count(n) > 1}
        if dupes:
            raise ValueError(f"duplicate response names: {sorted(dupes)}")

        pset = set(pnames)
        catset = set(self.categorical_names)
        for g in self.sum_groups:
            if g.cap <= 0:
                raise ValueError(
                    f"sum group {g.name!r}: cap must be positive, got {g.cap}"
                )
            unknown = [m for m in g.members if m not in pset]
            if unknown:
                raise ValueError(f"sum group {g.name!r}: unknown member(s) {unknown}")
            cat_members = [m for m in g.members if m in catset]
            if cat_members:
                raise ValueError(
                    f"sum group {g.name!r}: categorical members not allowed "
                    f"(got {cat_members}) — sum groups are continuous only"
                )
            dupes = {m for m in g.members if g.members.count(m) > 1}
            if dupes:
                raise ValueError(
                    f"sum group {g.name!r}: duplicate member(s) {sorted(dupes)}"
                )

    @property
    def predictor_names(self) -> list[str]:
        return [p.name for p in self.predictors]

    @property
    def categorical_names(self) -> list[str]:
        return [p.name for p in self.predictors if isinstance(p, CategoricalSpec)]

    @property
    def continuous_names(self) -> list[str]:
        return [p.name for p in self.predictors if isinstance(p, PredictorSpec)]

    @property
    def response_names(self) -> list[str]:
        return [r.name for r in self.responses]

    def predictor(self, name: str) -> PredictorSpec | CategoricalSpec:
        for p in self.predictors:
            if p.name == name:
                return p
        raise KeyError(name)

    def response(self, name: str) -> ResponseSpec:
        for r in self.responses:
            if r.name == name:
                return r
        raise KeyError(name)


def spec_from_dict(d: dict) -> StudySpec:
    """Build a StudySpec from a plain dict (JSON-friendly); tolerant of missing
    optional keys.  Used by the CLI ``--spec`` files and the study store."""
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


def spec_to_dict(spec: StudySpec) -> dict:
    """Canonical JSON-friendly dict for a StudySpec (inverse of spec_from_dict)."""
    predictors = []
    for p in spec.predictors:
        if isinstance(p, CategoricalSpec):
            predictors.append({"name": p.name, "levels": list(p.levels), "ordered": p.ordered})
        else:
            predictors.append({"name": p.name, "min": p.min, "max": p.max, "units": p.units})
    responses = [
        {
            "name": r.name,
            "direction": r.direction,
            "role": r.role,
            "weight": r.weight,
            "target": r.target,
            "band": r.band,
            "units": r.units,
        }
        for r in spec.responses
    ]
    sum_groups = [{"name": g.name, "members": list(g.members), "cap": g.cap} for g in spec.sum_groups]
    return {"name": spec.name, "predictors": predictors, "responses": responses, "sum_groups": sum_groups}
