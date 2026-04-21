"""Unit tests for ValidationPass and the batch validation API."""

import pytest

from symbolic_expr.core.nodes import Var, Const, sqrt, log
from symbolic_expr.core.errors import (
    UndefinedVariableError,
    DivisionByZeroError,
    DomainError,
    ValidationError,
)
from symbolic_expr.passes.validation import ValidationPass


def validate(expr, env):
    """Helper: run ValidationPass and return the error list."""
    return ValidationPass().run(expr, env)


# ------------------------------------------------------------------
# Individual checks
# ------------------------------------------------------------------

class TestUndefinedVariable:

    def test_present_variable_is_valid(self):
        errors = validate(Var("x"), {"x": 5})
        assert errors == []

    def test_missing_variable_produces_error(self):
        errors = validate(Var("x"), {})
        assert len(errors) == 1
        assert isinstance(errors[0], UndefinedVariableError)

    def test_error_names_the_missing_variable(self):
        errors = validate(Var("price"), {})
        assert "price" in str(errors[0])

    def test_multiple_missing_variables(self):
        x = Var("x")
        y = Var("y")
        errors = validate(x + y, {})
        names = {e.variable for e in errors if hasattr(e, "variable")}
        assert "x" in names and "y" in names


class TestDivisionByZero:

    def test_nonzero_denominator_is_valid(self):
        x = Var("x")
        y = Var("y")
        errors = validate(x / y, {"x": 10, "y": 2})
        assert errors == []

    def test_zero_denominator_produces_error(self):
        x = Var("x")
        y = Var("y")
        errors = validate(x / y, {"x": 10, "y": 0})
        assert len(errors) == 1
        assert isinstance(errors[0], DivisionByZeroError)

    def test_literal_zero_denominator(self):
        x = Var("x")
        errors = validate(x / Const(0), {"x": 5})
        assert any(isinstance(e, DivisionByZeroError) for e in errors)

    def test_missing_denominator_skips_div_check(self):
        # When denominator variable is undefined, we should NOT also
        # report a DivisionByZeroError (that would be confusing).
        x = Var("x")
        y = Var("y")
        errors = validate(x / y, {"x": 10})   # y is undefined
        types = [type(e) for e in errors]
        assert DivisionByZeroError not in types


class TestDomainErrors:

    def test_sqrt_positive_is_valid(self):
        x = Var("x")
        errors = validate(sqrt(x), {"x": 4})
        assert errors == []

    def test_sqrt_zero_is_valid(self):
        x = Var("x")
        errors = validate(sqrt(x), {"x": 0})
        assert errors == []

    def test_sqrt_negative_produces_error(self):
        x = Var("x")
        errors = validate(sqrt(x), {"x": -1})
        assert len(errors) == 1
        assert isinstance(errors[0], DomainError)

    def test_log_positive_is_valid(self):
        x = Var("x")
        errors = validate(log(x), {"x": 1})
        assert errors == []

    def test_log_zero_produces_error(self):
        x = Var("x")
        errors = validate(log(x), {"x": 0})
        assert any(isinstance(e, DomainError) for e in errors)

    def test_log_negative_produces_error(self):
        x = Var("x")
        errors = validate(log(x), {"x": -3})
        assert any(isinstance(e, DomainError) for e in errors)


# ------------------------------------------------------------------
# Batch validation API
# ------------------------------------------------------------------

class TestValidateBatch:

    def test_all_valid_returns_empty(self):
        x = Var("x")
        failures = (x + 1).validate_batch([{"x": 1}, {"x": 2}, {"x": 3}])
        assert failures == []

    def test_single_failure_reported(self):
        x = Var("x")
        y = Var("y")
        formula  = x / y
        failures = formula.validate_batch([
            {"x": 10, "y": 5},
            {"x": 10, "y": 0},   # invalid
            {"x": 10, "y": 2},
        ])
        indices = [idx for idx, _ in failures]
        assert 1 in indices

    def test_multiple_failures_reported(self):
        x = Var("x")
        y = Var("y")
        formula  = x / y
        failures = formula.validate_batch([
            {"x": 1, "y": 0},   # invalid
            {"x": 2, "y": 2},   # valid
            {"x": 3, "y": 0},   # invalid
        ])
        invalid_indices = {idx for idx, _ in failures}
        assert invalid_indices == {0, 2}

    def test_evaluate_batch_valid(self):
        x = Var("x")
        results = (x * 2).evaluate_batch([
            {"x": 1}, {"x": 2}, {"x": 3}
        ])
        assert results == [2.0, 4.0, 6.0]

    def test_evaluate_batch_raises_on_any_failure(self):
        x = Var("x")
        y = Var("y")
        formula = x / y
        with pytest.raises(DivisionByZeroError):
            formula.evaluate_batch([
                {"x": 10, "y": 5},
                {"x": 10, "y": 0},
            ])

    def test_evaluate_batch_no_partial_results_on_failure(self):
        """No results should be produced if any input is invalid."""
        x = Var("x")
        y = Var("y")
        formula  = x / y
        executed = []

        try:
            for result in formula.evaluate_batch([
                {"x": 10, "y": 0},
                {"x": 10, "y": 2},
            ]):
                executed.append(result)
        except Exception:
            pass

        assert executed == [], (
            "evaluate_batch must not yield partial results when validation fails"
        )
