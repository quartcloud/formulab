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
    predictors: tuple[PredictorSpec, ...]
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
        for g in self.sum_groups:
            if g.cap <= 0:
                raise ValueError(
                    f"sum group {g.name!r}: cap must be positive, got {g.cap}"
                )
            unknown = [m for m in g.members if m not in pset]
            if unknown:
                raise ValueError(f"sum group {g.name!r}: unknown member(s) {unknown}")
            dupes = {m for m in g.members if g.members.count(m) > 1}
            if dupes:
                raise ValueError(
                    f"sum group {g.name!r}: duplicate member(s) {sorted(dupes)}"
                )

    @property
    def predictor_names(self) -> list[str]:
        return [p.name for p in self.predictors]

    @property
    def response_names(self) -> list[str]:
        return [r.name for r in self.responses]

    def predictor(self, name: str) -> PredictorSpec:
        for p in self.predictors:
            if p.name == name:
                return p
        raise KeyError(name)

    def response(self, name: str) -> ResponseSpec:
        for r in self.responses:
            if r.name == name:
                return r
        raise KeyError(name)
