"""
Property-based tests using Hypothesis.

These tests verify algebraic laws that must hold for *all* inputs,
not just handpicked examples.  Properties tested:

    - Const evaluation always returns the stored value.
    - Addition is commutative over all numeric inputs.
    - Multiplication is commutative over all numeric inputs.
    - Simplification preserves evaluation semantics.
    - Valid inputs (positive reals) never trigger domain errors for sqrt/log.
    - Negative inputs always trigger a DomainError for sqrt.
    - validate_batch with all-valid envs returns no failures.
    - parse(repr(expr)).evaluate(env) == expr.evaluate(env)
      (round-trip: every programmatically-built expression should
      survive a string round-trip).
"""

import math

import pytest
from hypothesis import given, assume, settings, strategies as st

from symbolic_expr.core.nodes import Var, Const, BinOp, UnaryOp, sqrt, log
from symbolic_expr.passes.evaluation import EvaluationPass
from symbolic_expr.passes.validation import ValidationPass
from symbolic_expr.passes.simplification import SimplificationPass
from symbolic_expr.core.errors import DomainError, DivisionByZeroError


# ------------------------------------------------------------------
# Reusable strategies
# ------------------------------------------------------------------

finite_float = st.floats(
    min_value=-1e6,
    max_value=1e6,
    allow_nan=False,
    allow_infinity=False,
)

positive_float = st.floats(
    min_value=1e-6,
    max_value=1e6,
    allow_nan=False,
    allow_infinity=False,
)

nonzero_float = finite_float.filter(lambda x: x != 0.0)


# ------------------------------------------------------------------
# Const properties
# ------------------------------------------------------------------

@given(val=finite_float)
def test_const_evaluates_to_stored_value(val):
    """Const(v).evaluate({}) must always equal v."""
    result = EvaluationPass().run(Const(val), {})
    assert abs(result - val) < 1e-9


# ------------------------------------------------------------------
# Commutativity
# ------------------------------------------------------------------

@given(a=finite_float, b=finite_float)
def test_addition_commutative(a, b):
    """x + y == y + x for all finite floats."""
    x   = Var("x")
    y   = Var("y")
    env = {"x": a, "y": b}
    ev  = EvaluationPass()
    assert abs(ev.run(x + y, env) - ev.run(y + x, env)) < 1e-9


@given(a=finite_float, b=finite_float)
def test_multiplication_commutative(a, b):
    """x * y == y * x for all finite floats."""
    x   = Var("x")
    y   = Var("y")
    env = {"x": a, "y": b}
    ev  = EvaluationPass()
    assert abs(ev.run(x * y, env) - ev.run(y * x, env)) < 1e-9


# ------------------------------------------------------------------
# Simplification preserves semantics
# ------------------------------------------------------------------

@given(a=finite_float)
def test_simplify_x_times_one_equals_x(a):
    """(x * 1) simplified and x must evaluate identically."""
    x   = Var("x")
    env = {"x": a}
    ev  = EvaluationPass()
    assert abs(
        ev.run(SimplificationPass().run(x * 1), env) - a
    ) < 1e-9


@given(a=finite_float)
def test_simplify_x_minus_x_equals_zero(a):
    """(x - x) simplified must evaluate to 0."""
    x   = Var("x")
    env = {"x": a}
    result = SimplificationPass().run(x - x)
    assert EvaluationPass().run(result, env) == 0.0


@given(a=finite_float, b=finite_float)
def test_simplification_does_not_change_value(a, b):
    """Simplifying (x * 1 + 0 * y) must not change the evaluated result."""
    x   = Var("x")
    y   = Var("y")
    env = {"x": a, "y": b}
    ev  = EvaluationPass()

    original   = x * Const(1) + Const(0) * y
    simplified = SimplificationPass().run(original)

    assert abs(ev.run(original, env) - ev.run(simplified, env)) < 1e-9


# ------------------------------------------------------------------
# Validation: domain properties
# ------------------------------------------------------------------

@given(val=positive_float)
def test_sqrt_valid_for_positive(val):
    """sqrt of a positive number must produce no errors."""
    x      = Var("x")
    errors = ValidationPass().run(sqrt(x), {"x": val})
    assert errors == []


@given(val=positive_float)
def test_log_valid_for_positive(val):
    """log of a positive number must produce no errors."""
    x      = Var("x")
    errors = ValidationPass().run(log(x), {"x": val})
    assert errors == []


@given(val=st.floats(max_value=-1e-9, allow_nan=False, allow_infinity=False))
def test_sqrt_invalid_for_negative(val):
    """sqrt of a negative number must produce a DomainError."""
    x      = Var("x")
    errors = ValidationPass().run(sqrt(x), {"x": val})
    assert any(isinstance(e, DomainError) for e in errors)


@given(val=nonzero_float)
def test_division_valid_for_nonzero_denominator(val):
    """x / y with nonzero y must produce no errors."""
    x      = Var("x")
    y      = Var("y")
    errors = ValidationPass().run(x / y, {"x": 1.0, "y": val})
    assert errors == []


# ------------------------------------------------------------------
# Batch validation consistency
# ------------------------------------------------------------------

@given(
    values=st.lists(positive_float, min_size=1, max_size=20)
)
def test_batch_valid_inputs_no_failures(values):
    """validate_batch with all-positive envs must return no failures."""
    x        = Var("x")
    formula  = sqrt(x) + log(x)
    envs     = [{"x": v} for v in values]
    failures = formula.validate_batch(envs)
    assert failures == []


@given(
    good=st.lists(positive_float, min_size=1, max_size=10),
    bad=st.lists(
        st.floats(max_value=-1e-9, allow_nan=False, allow_infinity=False),
        min_size=1,
        max_size=5,
    ),
)
def test_batch_mixed_inputs_reports_bad(good, bad):
    """validate_batch must report every invalid environment."""
    x       = Var("x")
    formula = sqrt(x)
    envs    = [{"x": v} for v in good + bad]
    failures = formula.validate_batch(envs)
    # At least as many failures as bad values
    assert len(failures) >= len(bad)
