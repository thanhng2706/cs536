"""Unit tests for the expression parser and combinator library."""

import pytest

from symbolic_expr.core.nodes import Var, Const, BinOp, UnaryOp
from symbolic_expr.core.errors import ParseError
from symbolic_expr.parser.parser import parse


# ------------------------------------------------------------------
# Atomic expressions
# ------------------------------------------------------------------

class TestParseAtoms:

    def test_integer(self):
        expr = parse("42")
        assert isinstance(expr, Const) and expr.value == 42.0

    def test_float(self):
        expr = parse("3.14")
        assert isinstance(expr, Const) and abs(expr.value - 3.14) < 1e-9

    def test_variable(self):
        expr = parse("price")
        assert isinstance(expr, Var) and expr.name == "price"

    def test_variable_with_underscore(self):
        expr = parse("x_1")
        assert isinstance(expr, Var) and expr.name == "x_1"

    def test_whitespace_around_atom(self):
        expr = parse("  42  ")
        assert isinstance(expr, Const) and expr.value == 42.0


# ------------------------------------------------------------------
# Binary operators and precedence
# ------------------------------------------------------------------

class TestBinaryOps:

    def test_addition(self):
        expr = parse("x + y")
        assert isinstance(expr, BinOp) and expr.op == "+"

    def test_subtraction(self):
        expr = parse("x - y")
        assert isinstance(expr, BinOp) and expr.op == "-"

    def test_multiplication(self):
        expr = parse("x * y")
        assert isinstance(expr, BinOp) and expr.op == "*"

    def test_division(self):
        expr = parse("x / y")
        assert isinstance(expr, BinOp) and expr.op == "/"

    def test_mul_before_add(self):
        # x + y * z  =>  x + (y * z)
        expr = parse("x + y * z")
        assert expr.op == "+"
        assert isinstance(expr.right, BinOp) and expr.right.op == "*"

    def test_parens_override_precedence(self):
        # (x + y) * z  =>  (x + y) * z
        expr = parse("(x + y) * z")
        assert expr.op == "*"
        assert isinstance(expr.left, BinOp) and expr.left.op == "+"

    def test_left_associativity(self):
        # a - b - c  =>  (a - b) - c
        expr = parse("a - b - c")
        assert expr.op == "-"
        assert isinstance(expr.left, BinOp) and expr.left.op == "-"


# ------------------------------------------------------------------
# Unary operations
# ------------------------------------------------------------------

class TestUnaryOps:

    def test_sqrt(self):
        expr = parse("sqrt(x)")
        assert isinstance(expr, UnaryOp) and expr.op == "sqrt"

    def test_log(self):
        expr = parse("log(x)")
        assert isinstance(expr, UnaryOp) and expr.op == "log"

    def test_abs(self):
        expr = parse("abs(x)")
        assert isinstance(expr, UnaryOp) and expr.op == "abs"

    def test_unary_negation(self):
        expr = parse("-x")
        assert isinstance(expr, UnaryOp) and expr.op == "neg"

    def test_nested_function(self):
        expr = parse("sqrt(x * x + y * y)")
        assert isinstance(expr, UnaryOp) and expr.op == "sqrt"


# ------------------------------------------------------------------
# Round-trip: parse then evaluate
# ------------------------------------------------------------------

class TestParseAndEvaluate:

    def test_pricing_formula(self):
        expr   = parse("(price - discount) / quantity")
        result = expr.evaluate({"price": 100, "discount": 20, "quantity": 4})
        assert result == 20.0

    def test_constant_expression(self):
        expr = parse("3 + 4 * 2")
        assert expr.evaluate({}) == 11.0

    def test_snr_formula(self):
        import math
        expr   = parse("10 * log(signal / noise)")
        result = expr.evaluate({"signal": 100.0, "noise": 10.0})
        assert abs(result - 10 * math.log(10)) < 1e-9

    def test_nested_parens(self):
        expr   = parse("((a + b) * (c - d))")
        result = expr.evaluate({"a": 3, "b": 2, "c": 7, "d": 4})
        assert result == 15.0


# ------------------------------------------------------------------
# Error messages — must include source and position pointer
# ------------------------------------------------------------------

class TestParseErrors:

    def test_unexpected_character(self):
        with pytest.raises(ParseError) as exc_info:
            parse("x @ y")
        assert "^" in str(exc_info.value)

    def test_unclosed_parenthesis(self):
        with pytest.raises(ParseError):
            parse("(x + y")

    def test_unknown_function(self):
        with pytest.raises(ParseError) as exc_info:
            parse("exp(x)")
        assert "exp" in str(exc_info.value)

    def test_error_position_is_set(self):
        with pytest.raises(ParseError) as exc_info:
            parse("x + * y")
        assert exc_info.value.position is not None

    def test_source_is_set_in_error(self):
        source = "x + @ y"
        with pytest.raises(ParseError) as exc_info:
            parse(source)
        assert exc_info.value.source == source


# ------------------------------------------------------------------
# Combinator library primitives
# ------------------------------------------------------------------

class TestCombinatorPrimitives:
    """Direct tests for the combinator library."""

    def test_literal_success(self):
        from symbolic_expr.parser.combinator import literal, ParseState
        result = literal("hello")(ParseState("hello world"))
        assert result.success and result.value == "hello"

    def test_literal_failure(self):
        from symbolic_expr.parser.combinator import literal, ParseState
        result = literal("world")(ParseState("hello world"))
        assert not result.success
        assert "world" in result.error

    def test_choice_first_wins(self):
        from symbolic_expr.parser.combinator import choice, literal, ParseState
        p = choice(literal("a"), literal("b"))
        assert p(ParseState("a")).value == "a"

    def test_choice_second_fallback(self):
        from symbolic_expr.parser.combinator import choice, literal, ParseState
        p = choice(literal("a"), literal("b"))
        assert p(ParseState("b")).value == "b"

    def test_many_zero(self):
        from symbolic_expr.parser.combinator import many, satisfy, ParseState
        p = many(satisfy(str.isdigit))
        result = p(ParseState("abc"))
        assert result.success and result.value == []

    def test_many_collects_all(self):
        from symbolic_expr.parser.combinator import many, satisfy, ParseState
        p = many(satisfy(str.isdigit))
        result = p(ParseState("123abc"))
        assert result.value == ["1", "2", "3"]

    def test_many1_fails_on_empty(self):
        from symbolic_expr.parser.combinator import many1, satisfy, ParseState
        p = many1(satisfy(str.isdigit, "digit"))
        assert not p(ParseState("abc")).success

    def test_fmap_transforms_result(self):
        from symbolic_expr.parser.combinator import (
            fmap, many1, satisfy, ParseState
        )
        p = fmap(
            many1(satisfy(str.isdigit, "digit")),
            lambda ds: int("".join(ds)),
        )
        result = p(ParseState("42"))
        assert result.success and result.value == 42

    def test_optional_returns_default_on_failure(self):
        from symbolic_expr.parser.combinator import (
            optional, literal, ParseState
        )
        p = optional(literal("x"), default="fallback")
        result = p(ParseState("y"))
        assert result.success and result.value == "fallback"

    def test_end_of_input_success(self):
        from symbolic_expr.parser.combinator import end_of_input, ParseState
        result = end_of_input()(ParseState(""))
        assert result.success

    def test_end_of_input_failure(self):
        from symbolic_expr.parser.combinator import end_of_input, ParseState
        result = end_of_input()(ParseState("x"))
        assert not result.success
