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
    off_value: float | None = None  # where this predictor sits when "parked" (default: min)

    def __post_init__(self):
        if self.min >= self.max:
            raise ValueError(
                f"predictor {self.name!r}: min ({self.min}) must be below max ({self.max})"
            )
        if self.off_value is not None and not (self.min <= self.off_value <= self.max):
            raise ValueError(
                f"predictor {self.name!r}: off_value ({self.off_value}) must lie within "
                f"[{self.min}, {self.max}]"
            )


@dataclass(frozen=True)
class CategoricalSpec:
    """Predictor taking one of a fixed set of levels (e.g., supplier, equipment)."""

    name: str
    levels: tuple[str, ...] = ()
    ordered: bool = False  # True for ordinal levels (low/med/high -> 0..k-1)
    off_value: str | None = None  # level used when "parked" (default: first level)

    def __post_init__(self):
        if not self.levels:
            raise ValueError(f"categorical predictor {self.name!r} requires at least one level in 'levels'")
        dupes = {lv for lv in self.levels if self.levels.count(lv) > 1}
        if dupes:
            raise ValueError(
                f"categorical predictor {self.name!r}: duplicate levels {sorted(dupes)}"
            )
        if self.off_value is not None and self.off_value not in self.levels:
            raise ValueError(
                f"categorical predictor {self.name!r}: off_value {self.off_value!r} "
                f"is not one of the levels {list(self.levels)}"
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
    formula: str | None = None  # computed response: arithmetic expression over continuous predictors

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
        if self.formula is not None and not isinstance(self.formula, str):
            raise ValueError(f"response {self.name!r}: formula must be a string or None")


@dataclass(frozen=True)
class SumGroup:
    """Predictors whose values must sum to at most ``cap`` (bounded-sum group)."""

    name: str
    members: tuple[str, ...]
    cap: float


@dataclass(frozen=True)
class CardinalityGroup:
    """Predictor subset with a bound on how many members may be "active".

    A member is *active* when its value differs from the predictor's off-value
    (``min`` for continuous predictors, first level for categorical ones, or an
    explicit ``off_value`` override).  ``min_active``/``max_active`` bound the
    count of active members; "exactly N" is ``min_active == max_active == N``.
    """

    name: str
    members: tuple[str, ...]
    min_active: int | None = None
    max_active: int | None = None

    def __post_init__(self):
        if not self.members:
            raise ValueError(f"cardinality group {self.name!r}: members must not be empty")
        dupes = {m for m in self.members if self.members.count(m) > 1}
        if dupes:
            raise ValueError(
                f"cardinality group {self.name!r}: duplicate member(s) {sorted(dupes)}"
            )
        if self.min_active is None and self.max_active is None:
            raise ValueError(
                f"cardinality group {self.name!r}: requires at least one bound "
                f"(min_active and/or max_active)"
            )
        if self.min_active is not None and self.min_active < 0:
            raise ValueError(
                f"cardinality group {self.name!r}: min_active must be >= 0, got {self.min_active}"
            )
        if self.max_active is not None and self.max_active < 0:
            raise ValueError(
                f"cardinality group {self.name!r}: max_active must be >= 0, got {self.max_active}"
            )
        if (
            self.min_active is not None
            and self.max_active is not None
            and self.min_active > self.max_active
        ):
            raise ValueError(
                f"cardinality group {self.name!r}: min_active ({self.min_active}) "
                f"cannot exceed max_active ({self.max_active})"
            )
        if self.min_active is not None and self.min_active > len(self.members):
            raise ValueError(
                f"cardinality group {self.name!r}: min_active ({self.min_active}) "
                f"exceeds the number of members ({len(self.members)})"
            )


@dataclass(frozen=True)
class StudySpec:
    name: str
    predictors: tuple[PredictorSpec | CategoricalSpec, ...]
    responses: tuple[ResponseSpec, ...]
    sum_groups: tuple[SumGroup, ...] = field(default_factory=tuple)
    cardinality_groups: tuple[CardinalityGroup, ...] = field(default_factory=tuple)
    sparsity_budget: int | None = None  # study-wide "at most k active predictors" (None = unconstrained)
    sparsity_explore: bool = True  # default: exploratory picks follow the study's sparsity setting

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
        contset = set(self.continuous_names)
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

        gnames = [g.name for g in self.cardinality_groups]
        dupes = {n for n in gnames if gnames.count(n) > 1}
        if dupes:
            raise ValueError(f"duplicate cardinality group name(s): {sorted(dupes)}")
        for g in self.cardinality_groups:
            unknown = [m for m in g.members if m not in pset]
            if unknown:
                raise ValueError(
                    f"cardinality group {g.name!r}: unknown member(s) {unknown}"
                )

        self._validate_formulas(contset, catset)

        if self.sparsity_budget is not None and self.sparsity_budget < 1:
            raise ValueError(
                f"sparsity budget must be >= 1 (None for no budget), got {self.sparsity_budget}"
            )

        if self.effective_cardinality_groups:
            from formulab.cardinality import cardinality_feasible

            if not cardinality_feasible(self):
                raise ValueError(
                    "cardinality constraints are jointly infeasible: no active-set "
                    "assignment satisfies all groups (check overlapping min/max bounds)"
                )

    def _validate_formulas(self, contset: set[str], catset: set[str]) -> None:
        """Validate formula responses against the study's predictor names."""
        from formulab.formula import SAFE_NAMES, compile_formula, names_in_formula

        allowed = contset | set(SAFE_NAMES)
        for r in self.responses:
            if r.formula is None:
                continue
            expr = r.formula.strip()
            if not expr:
                raise ValueError(f"response {r.name!r}: formula is empty")
            try:
                names = names_in_formula(expr)
            except ValueError as exc:
                raise ValueError(f"response {r.name!r}: bad formula {r.formula!r}: {exc}") from exc
            cats = sorted(names & catset)
            if cats:
                raise ValueError(
                    f"response {r.name!r}: formula references categorical predictor(s) {cats} "
                    "— formula responses are continuous-only in v1"
                )
            unknown = sorted(names - allowed)
            if unknown:
                raise ValueError(
                    f"response {r.name!r}: formula references unknown name(s) {unknown} "
                    f"(available: continuous predictors {sorted(contset)} and math names "
                    f"{sorted(SAFE_NAMES)})"
                )
            compile_formula(expr, allowed)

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

    @property
    def effective_cardinality_groups(self) -> tuple[CardinalityGroup, ...]:
        """User-defined cardinality groups, plus the implicit study-wide
        sparsity-budget group (a max-active bound over *all* predictors) when
        ``sparsity_budget`` is set.  This is the one view consumers enforce."""
        groups = list(self.cardinality_groups)
        if self.sparsity_budget is not None:
            groups.append(
                CardinalityGroup(
                    name="__sparsity_budget__",
                    members=tuple(self.predictor_names),
                    max_active=self.sparsity_budget,
                )
            )
        return tuple(groups)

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
                CategoricalSpec(name=p["name"], levels=tuple(p["levels"]), ordered=bool(p.get("ordered", False)),
                                off_value=p.get("off_value"))
            )
        else:
            off = p.get("off_value")
            predictors.append(PredictorSpec(name=p["name"], min=float(p.get("min", 0.0)), max=float(p["max"]), units=p.get("units", ""),
                                            off_value=None if off is None else float(off)))
    responses = tuple(
        ResponseSpec(
            name=r["name"],
            direction=r.get("direction", "maximize"),
            role=r.get("role", "optimize"),
            weight=float(r.get("weight", 1.0)),
            target=r.get("target"),
            band=r.get("band"),
            units=r.get("units", ""),
            formula=r.get("formula"),
        )
        for r in d["responses"]
    )
    groups = tuple(
        SumGroup(name=g["name"], members=tuple(g["members"]), cap=float(g["cap"]))
        for g in d.get("sum_groups", ())
    )
    card_groups = tuple(
        CardinalityGroup(
            name=g["name"],
            members=tuple(g["members"]),
            min_active=g.get("min_active"),
            max_active=g.get("max_active"),
        )
        for g in d.get("cardinality_groups", ())
    )
    return StudySpec(
        name=d.get("name", "study"),
        predictors=tuple(predictors),
        responses=responses,
        sum_groups=groups,
        cardinality_groups=card_groups,
        sparsity_budget=d.get("sparsity_budget"),
        sparsity_explore=bool(d.get("sparsity_explore", True)),
    )


def spec_to_dict(spec: StudySpec) -> dict:
    """Canonical JSON-friendly dict for a StudySpec (inverse of spec_from_dict)."""
    predictors = []
    for p in spec.predictors:
        if isinstance(p, CategoricalSpec):
            predictors.append({"name": p.name, "levels": list(p.levels), "ordered": p.ordered,
                               "off_value": p.off_value})
        else:
            predictors.append({"name": p.name, "min": p.min, "max": p.max, "units": p.units,
                               "off_value": p.off_value})
    responses = []
    for r in spec.responses:
        d = {
            "name": r.name,
            "direction": r.direction,
            "role": r.role,
            "weight": r.weight,
            "target": r.target,
            "band": r.band,
            "units": r.units,
        }
        if r.formula is not None:
            d["formula"] = r.formula
        responses.append(d)
    sum_groups = [{"name": g.name, "members": list(g.members), "cap": g.cap} for g in spec.sum_groups]
    card_groups = [
        {"name": g.name, "members": list(g.members), "min_active": g.min_active, "max_active": g.max_active}
        for g in spec.cardinality_groups
    ]
    return {
        "name": spec.name,
        "predictors": predictors,
        "responses": responses,
        "sum_groups": sum_groups,
        "cardinality_groups": card_groups,
        "sparsity_budget": spec.sparsity_budget,
        "sparsity_explore": spec.sparsity_explore,
    }
