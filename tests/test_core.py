"""Unit tests for core expression nodes and operator overloading."""

import pytest

from symbolic_expr.core.nodes import Var, Const, BinOp, UnaryOp, sqrt, log
from symbolic_expr.core.errors import (
    ValidationError,
    DivisionByZeroError,
    UndefinedVariableError,
)


# ------------------------------------------------------------------
# Const
# ------------------------------------------------------------------

class TestConst:
    """Tests for the Const node."""

    def test_integer_stored_as_float(self):
        assert Const(42).value == 42.0

    def test_float_stored(self):
        assert abs(Const(3.14).value - 3.14) < 1e-9

    def test_rejects_string(self):
        with pytest.raises(TypeError):
            Const("hello")

    def test_rejects_none(self):
        with pytest.raises(TypeError):
            Const(None)

    def test_repr_integer_has_no_decimal(self):
        assert repr(Const(5)) == "5"

    def test_repr_float_has_decimal(self):
        assert "." in repr(Const(3.14))


# ------------------------------------------------------------------
# Var
# ------------------------------------------------------------------

class TestVar:
    """Tests for the Var node."""

    def test_name_stored(self):
        assert Var("price").name == "price"

    def test_empty_name_raises(self):
        with pytest.raises(ValueError):
            Var("")

    def test_non_string_raises(self):
        with pytest.raises(ValueError):
            Var(42)

    def test_repr_is_name(self):
        assert repr(Var("x")) == "x"


# ------------------------------------------------------------------
# BinOp
# ------------------------------------------------------------------

class TestBinOp:
    """Tests for the BinOp node."""

    def test_valid_op_stored(self):
        x = Var("x")
        y = Var("y")
        node = BinOp("+", x, y)
        assert node.op == "+"

    def test_invalid_op_raises(self):
        with pytest.raises(ValueError):
            BinOp("**", Var("x"), Var("y"))

    def test_repr_includes_op(self):
        node = BinOp("+", Var("a"), Var("b"))
        assert "+" in repr(node)


# ------------------------------------------------------------------
# Operator overloading builds correct trees
# ------------------------------------------------------------------

class TestOperatorOverloading:
    """Verify that Python operators produce the expected AST nodes."""

    def setup_method(self):
        self.x = Var("x")
        self.y = Var("y")

    def test_add_produces_binop(self):
        expr = self.x + self.y
        assert isinstance(expr, BinOp) and expr.op == "+"

    def test_sub_produces_binop(self):
        expr = self.x - self.y
        assert isinstance(expr, BinOp) and expr.op == "-"

    def test_mul_produces_binop(self):
        expr = self.x * self.y
        assert isinstance(expr, BinOp) and expr.op == "*"

    def test_div_produces_binop(self):
        expr = self.x / self.y
        assert isinstance(expr, BinOp) and expr.op == "/"

    def test_scalar_rhs_wrapped_in_const(self):
        expr = self.x + 5
        assert isinstance(expr.right, Const)
        assert expr.right.value == 5.0

    def test_scalar_lhs_wrapped_in_const(self):
        expr = 3 * self.x
        assert isinstance(expr.left, Const)
        assert expr.left.value == 3.0

    def test_negation_produces_unary_neg(self):
        expr = -self.x
        assert isinstance(expr, UnaryOp) and expr.op == "neg"

    def test_chained_ops_nest_correctly(self):
        # (x + y) * 2 should have a BinOp('+') as the left child
        expr = (self.x + self.y) * 2
        assert expr.op == "*"
        assert expr.left.op == "+"


# ------------------------------------------------------------------
# evaluate() — single-environment high-level API
# ------------------------------------------------------------------

class TestEvaluateSingleEnv:
    """Tests for Expr.evaluate()."""

    def test_const_evaluates(self):
        assert Const(7).evaluate({}) == 7.0

    def test_var_evaluates(self):
        assert Var("x").evaluate({"x": 4}) == 4.0

    def test_addition(self):
        x = Var("x")
        assert (x + 3).evaluate({"x": 7}) == 10.0

    def test_subtraction(self):
        x = Var("x")
        assert (x - 2).evaluate({"x": 5}) == 3.0

    def test_multiplication(self):
        x = Var("x")
        assert (x * 4).evaluate({"x": 3}) == 12.0

    def test_pricing_formula(self):
        price    = Var("price")
        discount = Var("discount")
        quantity = Var("quantity")
        formula  = (price - discount) / quantity
        result   = formula.evaluate({"price": 100, "discount": 20, "quantity": 4})
        assert result == 20.0

    def test_sqrt(self):
        x = Var("x")
        result = sqrt(x).evaluate({"x": 9.0})
        assert abs(result - 3.0) < 1e-9

    def test_division_by_zero_raises(self):
        x = Var("x")
        y = Var("y")
        with pytest.raises(DivisionByZeroError):
            (x / y).evaluate({"x": 10, "y": 0})

    def test_undefined_variable_raises(self):
        x = Var("x")
        with pytest.raises(UndefinedVariableError):
            x.evaluate({})

    def test_negation(self):
        x = Var("x")
        assert (-x).evaluate({"x": 5}) == -5.0

    def test_log(self):
        import math
        x = Var("x")
        result = log(x).evaluate({"x": math.e})
        assert abs(result - 1.0) < 1e-9
