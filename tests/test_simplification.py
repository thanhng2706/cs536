"""Unit tests for SimplificationPass."""

import pytest

from symbolic_expr.core.nodes import Var, Const, BinOp, UnaryOp
from symbolic_expr.passes.simplification import SimplificationPass


def simplify(expr):
    """Helper: run SimplificationPass on expr."""
    return SimplificationPass().run(expr)


# ------------------------------------------------------------------
# Additive identities
# ------------------------------------------------------------------

class TestAdditiveIdentities:

    def test_add_zero_right(self):
        x = Var("x")
        result = simplify(x + 0)
        assert isinstance(result, Var) and result.name == "x"

    def test_add_zero_left(self):
        x = Var("x")
        result = simplify(Const(0) + x)
        assert isinstance(result, Var) and result.name == "x"

    def test_subtract_zero(self):
        x = Var("x")
        result = simplify(x - 0)
        assert isinstance(result, Var) and result.name == "x"

    def test_subtract_self(self):
        x = Var("x")
        result = simplify(x - x)
        assert isinstance(result, Const) and result.value == 0.0


# ------------------------------------------------------------------
# Multiplicative identities
# ------------------------------------------------------------------

class TestMultiplicativeIdentities:

    def test_multiply_by_one_right(self):
        x = Var("x")
        result = simplify(x * 1)
        assert isinstance(result, Var) and result.name == "x"

    def test_multiply_by_one_left(self):
        x = Var("x")
        result = simplify(Const(1) * x)
        assert isinstance(result, Var) and result.name == "x"

    def test_multiply_by_zero_right(self):
        x = Var("x")
        result = simplify(x * 0)
        assert isinstance(result, Const) and result.value == 0.0

    def test_multiply_by_zero_left(self):
        x = Var("x")
        result = simplify(Const(0) * x)
        assert isinstance(result, Const) and result.value == 0.0

    def test_divide_by_one(self):
        x = Var("x")
        result = simplify(x / 1)
        assert isinstance(result, Var) and result.name == "x"

    def test_zero_divided_by_x(self):
        x = Var("x")
        result = simplify(Const(0) / x)
        assert isinstance(result, Const) and result.value == 0.0


# ------------------------------------------------------------------
# Constant folding
# ------------------------------------------------------------------

class TestConstantFolding:

    def test_fold_addition(self):
        result = simplify(Const(3) + Const(4))
        assert isinstance(result, Const) and result.value == 7.0

    def test_fold_subtraction(self):
        result = simplify(Const(10) - Const(3))
        assert isinstance(result, Const) and result.value == 7.0

    def test_fold_multiplication(self):
        result = simplify(Const(6) * Const(7))
        assert isinstance(result, Const) and result.value == 42.0

    def test_fold_division(self):
        result = simplify(Const(10) / Const(2))
        assert isinstance(result, Const) and result.value == 5.0

    def test_fold_unary_sqrt(self):
        result = simplify(UnaryOp("sqrt", Const(9)))
        assert isinstance(result, Const) and abs(result.value - 3.0) < 1e-9

    def test_fold_unary_neg(self):
        result = simplify(UnaryOp("neg", Const(5)))
        assert isinstance(result, Const) and result.value == -5.0


# ------------------------------------------------------------------
# Nested / composed simplifications
# ------------------------------------------------------------------

class TestNestedSimplification:

    def test_x_times_one_plus_x_minus_x(self):
        # (x * 1) + (x - x)  =>  x + 0  =>  x
        x = Var("x")
        result = simplify((x * 1) + (x - x))
        assert isinstance(result, Var) and result.name == "x"

    def test_deep_constant_folding(self):
        # ((2 + 3) * 4) - 1  =>  19
        result = simplify((Const(2) + Const(3)) * Const(4) - Const(1))
        assert isinstance(result, Const) and result.value == 19.0

    def test_simplification_preserves_semantics(self):
        """Simplified expression must evaluate identically to the original."""
        x = Var("x")
        original   = (x * 1) + (x - x) + (Const(2) * Const(3))
        simplified = simplify(original)

        from symbolic_expr.passes.evaluation import EvaluationPass
        eval_pass = EvaluationPass()
        env = {"x": 7}
        assert eval_pass.run(original, env) == eval_pass.run(simplified, env)
