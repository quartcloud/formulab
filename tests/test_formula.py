"""Tests for computed/formula responses: safe evaluator + spec shape."""

import numpy as np
import pytest

from formulab.formula import SAFE_NAMES, compile_formula, eval_formula, names_in_formula
from formulab.spec import (
    CategoricalSpec,
    PredictorSpec,
    ResponseSpec,
    StudySpec,
    spec_from_dict,
    spec_to_dict,
)


# --------------------------------------------------------------------------- #
# safe expression evaluator
# --------------------------------------------------------------------------- #


def test_compile_and_eval_linear():
    code = compile_formula("2*x1 + 3*x2", {"x1", "x2"} | SAFE_NAMES)
    out = eval_formula(code, {"x1": np.array([0.0, 1.0]), "x2": np.array([1.0, 0.0])})
    assert np.allclose(out, [3.0, 2.0])


def test_eval_scalar_columns():
    code = compile_formula("x1 * x2", {"x1", "x2"} | SAFE_NAMES)
    out = eval_formula(code, {"x1": 2.0, "x2": 3.0})
    assert float(out) == 6.0


def test_math_functions_and_constants():
    expr = "sin(x1) + exp(x2) + log(sqrt(abs(x1)) + 1) + pi * e"
    code = compile_formula(expr, {"x1", "x2"} | SAFE_NAMES)
    out = eval_formula(code, {"x1": np.array([0.0]), "x2": np.array([0.0])})
    expected = np.sin(0.0) + np.exp(0.0) + np.log(np.sqrt(0.0) + 1) + np.pi * np.e
    assert np.isclose(float(out), expected)


def test_min_max_are_elementwise():
    code = compile_formula("min(x1, x2) + max(x1, x2)", {"x1", "x2"} | SAFE_NAMES)
    out = eval_formula(code, {"x1": np.array([1.0, 5.0]), "x2": np.array([3.0, 2.0])})
    assert np.allclose(out, [4.0, 7.0])


def test_unknown_name_rejected():
    with pytest.raises(ValueError, match="unknown name"):
        compile_formula("x1 + foo", {"x1"} | SAFE_NAMES)


@pytest.mark.parametrize(
    "expr",
    [
        "x.__class__",  # attribute access
        "__import__('os')",  # builtin call
        "[x for x in [1]]",  # comprehension
        "lambda: 1",  # lambda
        "'text'",  # string constant
        "x1[0]",  # subscript
        "x1 if x1 else x2",  # conditional expression
        "x1 > 1",  # comparison
        "x1 := 2",  # walrus
        "min(x1, b=2)",  # keyword argument
    ],
)
def test_unsafe_syntax_rejected(expr):
    with pytest.raises(ValueError):
        compile_formula(expr, {"x1", "x2"} | SAFE_NAMES)


def test_calls_limited_to_safe_functions():
    with pytest.raises(ValueError):
        compile_formula("len([1, 2])", {"x1"} | SAFE_NAMES)


def test_names_in_formula():
    assert names_in_formula("x1*x2 + sin(x3)") == {"x1", "x2", "x3", "sin"}


def test_names_in_formula_syntax_error():
    with pytest.raises(ValueError):
        names_in_formula("x1 +")


def test_division_by_zero_gives_inf():
    # numpy semantics: the formula must be finite over the feasible domain;
    # non-finite results are the user's responsibility, but must not crash.
    code = compile_formula("1/x1", {"x1"} | SAFE_NAMES)
    out = eval_formula(code, {"x1": np.array([0.0])})
    assert np.isinf(out[0])


# --------------------------------------------------------------------------- #
# spec shape: ResponseSpec.formula + StudySpec validation
# --------------------------------------------------------------------------- #


def _spec(responses, predictors=None):
    if predictors is None:
        predictors = (PredictorSpec(name="x1", min=0.0, max=10.0),)
    return StudySpec(name="s", predictors=predictors, responses=responses)


def test_formula_roundtrip():
    spec = _spec(
        (ResponseSpec(name="cost", formula="2*x1 + 3", direction="minimize"),),
    )
    d = spec_to_dict(spec)
    assert d["responses"][0]["formula"] == "2*x1 + 3"
    assert spec_from_dict(d) == spec


def test_spec_to_dict_omits_formula_when_none():
    spec = _spec((ResponseSpec(name="y"),))
    d = spec_to_dict(spec)
    assert "formula" not in d["responses"][0]


def test_spec_from_dict_reads_formula():
    d = {
        "predictors": [{"name": "x1", "min": 0.0, "max": 10.0}],
        "responses": [{"name": "cost", "formula": "x1 * 2", "direction": "minimize"}],
    }
    spec = spec_from_dict(d)
    assert spec.response("cost").formula == "x1 * 2"


def test_formula_default_is_none():
    assert ResponseSpec(name="y").formula is None


def test_formula_referencing_categorical_rejected():
    preds = (
        PredictorSpec(name="x1", min=0.0, max=10.0),
        CategoricalSpec(name="cat", levels=("a", "b")),
    )
    with pytest.raises(ValueError, match="categorical"):
        _spec((ResponseSpec(name="cost", formula="cat + x1"),), predictors=preds)


def test_formula_unknown_name_rejected_at_spec():
    with pytest.raises(ValueError, match="unknown name"):
        _spec((ResponseSpec(name="cost", formula="x1 + nope"),))


def test_formula_unsafe_syntax_rejected_at_spec():
    with pytest.raises(ValueError):
        _spec((ResponseSpec(name="cost", formula="x1.__class__"),))


def test_empty_formula_rejected():
    with pytest.raises(ValueError):
        _spec((ResponseSpec(name="cost", formula="   "),))


def test_formula_monitor_role_allowed():
    spec = _spec((ResponseSpec(name="cost", formula="x1", role="monitor"),))
    assert spec.response("cost").formula == "x1"
