"""Safe arithmetic evaluation for computed (formula) responses.

A formula response is an arithmetic expression over *continuous* predictors
(e.g. ``cost = 2*x1 + 3*x2``).  Expressions are parsed with :mod:`ast` and
validated against a strict whitelist before compilation: only numeric
constants, allowed names (predictor names + the safe math names below), and
arithmetic operators are accepted.  Attribute access, subscripts,
comprehensions, lambdas, strings, comparisons, and keyword arguments are
rejected — a formula can never reach the interpreter beyond its whitelist.

Evaluation is vectorized numpy: bind one column per predictor name and the
expression evaluates elementwise.  numpy semantics apply (division by zero
yields inf/nan), so a formula must be finite over the feasible domain.
"""

from __future__ import annotations

import ast
import math
from collections.abc import Mapping
from functools import lru_cache

import numpy as np

#: Math functions available inside formulas (numpy elementwise semantics).
SAFE_FUNCS: dict[str, object] = {
    "sin": np.sin,
    "cos": np.cos,
    "tan": np.tan,
    "exp": np.exp,
    "log": np.log,
    "sqrt": np.sqrt,
    "abs": np.abs,
    "min": np.minimum,
    "max": np.maximum,
    "pow": np.power,
}

#: Numeric constants available inside formulas.
SAFE_CONSTS: dict[str, float] = {"pi": math.pi, "e": math.e}

#: Every name a formula may use beyond its predictors.
SAFE_NAMES: frozenset[str] = frozenset(SAFE_FUNCS) | frozenset(SAFE_CONSTS)

_ALLOWED_BINOPS = (ast.Add, ast.Sub, ast.Mult, ast.Div, ast.FloorDiv, ast.Mod, ast.Pow)
_ALLOWED_UNARYOPS = (ast.UAdd, ast.USub)


def names_in_formula(expr: str) -> set[str]:
    """All bare names referenced by ``expr`` (predictors, functions, constants).

    Raises ValueError on a syntax error.
    """
    try:
        tree = ast.parse(expr, mode="eval")
    except SyntaxError as exc:
        raise ValueError(f"formula syntax error: {exc.msg}") from exc
    return {node.id for node in ast.walk(tree) if isinstance(node, ast.Name)}


def _validate_tree(tree: ast.Expression, allowed: frozenset[str]) -> None:
    """Walk the AST, rejecting anything outside the arithmetic whitelist."""
    for node in ast.walk(tree):
        if isinstance(node, ast.Expression):
            continue
        if isinstance(node, ast.Constant):
            if isinstance(node.value, bool) or not isinstance(node.value, (int, float)):
                raise ValueError(f"formula constant {node.value!r} is not a number")  # noqa: TRY004
            continue
        if isinstance(node, ast.Name):
            if not isinstance(node.ctx, ast.Load):
                raise ValueError("formula names must be read, not assigned")  # noqa: TRY004
            if node.id not in allowed:
                raise ValueError(
                    f"unknown name {node.id!r} in formula "
                    f"(allowed: predictors and {sorted(SAFE_NAMES)})"
                )
            continue
        if isinstance(node, ast.BinOp):
            if not isinstance(node.op, _ALLOWED_BINOPS):
                raise ValueError(f"formula operator {type(node.op).__name__} is not allowed")  # noqa: TRY004
            continue
        if isinstance(node, ast.UnaryOp):
            if not isinstance(node.op, _ALLOWED_UNARYOPS):
                raise ValueError(f"formula operator {type(node.op).__name__} is not allowed")  # noqa: TRY004
            continue
        if isinstance(node, ast.Call):
            func = node.func
            if not isinstance(func, ast.Name) or func.id not in SAFE_FUNCS:
                name = func.id if isinstance(func, ast.Name) else type(func).__name__
                raise ValueError(f"formula call {name!r} is not a safe math function")
            if node.keywords:
                raise ValueError("formula calls do not accept keyword arguments")
            continue
        if isinstance(node, (ast.operator, ast.unaryop, ast.expr_context)):
            continue  # operator/context metadata for already-validated nodes
        raise ValueError(
            f"formula syntax {type(node).__name__} is not allowed "
            "(arithmetic over predictors and safe math functions only)"
        )


@lru_cache(maxsize=1024)
def _compile_cached(expr: str, allowed: frozenset[str]):
    tree = ast.parse(expr, mode="eval")
    _validate_tree(tree, allowed)
    return compile(tree, "<formula>", "eval")


def compile_formula(expr: str, allowed_names: set[str] | frozenset[str]):
    """Validate and compile ``expr``; returns a code object for :func:`eval_formula`.

    ``allowed_names`` is the set of names the expression may reference
    (predictor names plus :data:`SAFE_NAMES`).  Raises ValueError on any
    syntax outside the whitelist or any name outside ``allowed_names``.
    """
    try:
        return _compile_cached(expr, frozenset(allowed_names))
    except SyntaxError as exc:
        raise ValueError(f"formula syntax error: {exc.msg}") from exc


def eval_formula(code, columns: Mapping[str, object]):
    """Evaluate a compiled formula with predictor columns bound.

    ``columns`` maps name -> array-like (or scalar); values are coerced to
    float numpy arrays, so the expression evaluates elementwise.  numpy
    floating-point warnings (divide-by-zero, invalid, overflow) are silenced:
    a formula must be finite over the feasible domain, and non-finite results
    are the user's responsibility, not a crash.
    """
    namespace: dict = {**SAFE_FUNCS, **SAFE_CONSTS}
    namespace.update({k: np.asarray(v, dtype=float) for k, v in columns.items()})
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        return eval(code, {"__builtins__": {}}, namespace)
