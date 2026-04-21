"""
Expression parser for the symbolic expression framework.

Parses human-readable arithmetic strings into Expr trees using the
custom parser combinator library in ``combinator.py``.

Grammar (BNF)
-------------
::

    expr          ::= additive
    additive      ::= multiplicative (('+' | '-') multiplicative)*
    multiplicative::= unary (('*' | '/') unary)*
    unary         ::= '-' unary | atom
    atom          ::= number | func_call | identifier | '(' expr ')'
    func_call     ::= identifier '(' expr ')'
    number        ::= digit+ ('.' digit+)?
    identifier    ::= alpha (alnum | '_')*
    digit         ::= '0' .. '9'
    alpha         ::= 'a'..'z' | 'A'..'Z' | '_'

Supported functions: ``sqrt``, ``log``, ``abs``

Example::

    from symbolic_expr.parser.parser import parse

    expr = parse("(price - discount) / quantity")
    expr.evaluate({"price": 100, "discount": 20, "quantity": 4})
    # => 20.0

    parse("sqrt(x * x + y * y)")
"""

from __future__ import annotations

from symbolic_expr.core.nodes import Var, Const, BinOp, UnaryOp
from symbolic_expr.core.expr import Expr
from symbolic_expr.core.errors import ParseError
from symbolic_expr.parser.combinator import (
    ParseState,
    ParseResult,
    Parser,
    satisfy,
    literal,
    many,
    many1,
    fmap,
    optional,
    token,
    choice,
    skip_whitespace,
)


_FUNCTION_NAMES = frozenset({"sqrt", "log", "abs"})


# ------------------------------------------------------------------
# Atomic parsers
# ------------------------------------------------------------------

def _parse_number(state: ParseState) -> ParseResult:
    """Parse a numeric literal: integer or decimal float."""
    int_part_result = token(
        many1(satisfy(str.isdigit, "digit"))
    )(state)
    if not int_part_result.success:
        return int_part_result

    integer_str = "".join(int_part_result.value)
    current     = int_part_result.state

    # Optional fractional part: '.' digit+
    dot_result = literal(".")(current)
    if dot_result.success:
        frac_result = many1(satisfy(str.isdigit, "digit"))(dot_result.state)
        if frac_result.success:
            frac_str    = "".join(frac_result.value)
            number_str  = f"{integer_str}.{frac_str}"
            return ParseResult(
                True,
                value=Const(float(number_str)),
                state=frac_result.state,
            )

    return ParseResult(
        True, value=Const(float(integer_str)), state=current
    )


def _parse_identifier(state: ParseState) -> ParseResult:
    """Parse an identifier: starts with a letter or underscore."""
    head = token(
        satisfy(lambda c: c.isalpha() or c == "_", "letter or underscore")
    )(state)
    if not head.success:
        return head

    tail = many(
        satisfy(lambda c: c.isalnum() or c == "_", "alphanumeric")
    )(head.state)

    name = head.value + "".join(tail.value)
    return ParseResult(True, value=name, state=tail.state)


# ------------------------------------------------------------------
# Recursive descent — each function is one grammar rule
# ------------------------------------------------------------------

def _parse_expr(state: ParseState) -> ParseResult:
    """Entry rule: parse a full expression."""
    return _parse_additive(state)


def _parse_additive(state: ParseState) -> ParseResult:
    """Parse additive expressions: multiplicative (('+' | '-') multiplicative)*"""
    result = _parse_multiplicative(state)
    if not result.success:
        return result

    left    = result.value
    current = result.state

    while True:
        op_result = token(choice(literal("+"), literal("-")))(current)
        if not op_result.success:
            break
        right_result = _parse_multiplicative(op_result.state)
        if not right_result.success:
            # Provide context: we saw an operator but couldn't parse RHS.
            return ParseResult(
                False,
                error=(
                    f"Expected expression after '{op_result.value}', "
                    f"but {right_result.error}"
                ),
                error_pos=right_result.error_pos,
            )
        left    = BinOp(op_result.value, left, right_result.value)
        current = right_result.state

    return ParseResult(True, value=left, state=current)


def _parse_multiplicative(state: ParseState) -> ParseResult:
    """Parse multiplicative expressions: unary (('*' | '/') unary)*"""
    result = _parse_unary(state)
    if not result.success:
        return result

    left    = result.value
    current = result.state

    while True:
        op_result = token(choice(literal("*"), literal("/")))(current)
        if not op_result.success:
            break
        right_result = _parse_unary(op_result.state)
        if not right_result.success:
            return ParseResult(
                False,
                error=(
                    f"Expected expression after '{op_result.value}', "
                    f"but {right_result.error}"
                ),
                error_pos=right_result.error_pos,
            )
        left    = BinOp(op_result.value, left, right_result.value)
        current = right_result.state

    return ParseResult(True, value=left, state=current)


def _parse_unary(state: ParseState) -> ParseResult:
    """Parse unary negation: '-' unary | atom."""
    neg = token(literal("-"))(state)
    if neg.success:
        operand_result = _parse_unary(neg.state)  # right-associative
        if operand_result.success:
            return ParseResult(
                True,
                value=UnaryOp("neg", operand_result.value),
                state=operand_result.state,
            )
    return _parse_atom(state)


def _parse_atom(state: ParseState) -> ParseResult:
    """Parse an atomic expression: number, function call, variable, or parens."""
    # Try number first to avoid confusing it with an identifier.
    num_result = _parse_number(state)
    if num_result.success:
        return num_result

    # Try identifier — may be a variable or a function call.
    id_result = _parse_identifier(state)
    if id_result.success:
        name = id_result.value

        # Is this a function call?
        paren_result = token(literal("("))(id_result.state)
        if paren_result.success:
            if name not in _FUNCTION_NAMES:
                return ParseResult(
                    False,
                    error=(
                        f"Unknown function '{name}'.  "
                        f"Supported functions: {sorted(_FUNCTION_NAMES)}"
                    ),
                    error_pos=id_result.state.pos,
                )
            arg_result = _parse_expr(paren_result.state)
            if not arg_result.success:
                return ParseResult(
                    False,
                    error=(
                        f"Expected argument inside {name}(...), "
                        f"but {arg_result.error}"
                    ),
                    error_pos=arg_result.error_pos,
                )
            close_result = token(literal(")"))(arg_result.state)
            if not close_result.success:
                return ParseResult(
                    False,
                    error=f"Expected ')' to close {name}(...)",
                    error_pos=arg_result.state.pos,
                )
            return ParseResult(
                True,
                value=UnaryOp(name, arg_result.value),
                state=close_result.state,
            )

        # Plain variable.
        return ParseResult(True, value=Var(name), state=id_result.state)

    # Try parenthesised sub-expression.
    open_result = token(literal("("))(state)
    if open_result.success:
        inner_result = _parse_expr(open_result.state)
        if not inner_result.success:
            return ParseResult(
                False,
                error=(
                    f"Expected expression inside parentheses, "
                    f"but {inner_result.error}"
                ),
                error_pos=inner_result.error_pos,
            )
        close_result = token(literal(")"))(inner_result.state)
        if not close_result.success:
            return ParseResult(
                False,
                error="Expected ')' to close parenthesised expression",
                error_pos=inner_result.state.pos,
            )
        return ParseResult(
            True,
            value=inner_result.value,
            state=close_result.state,
        )

    # Nothing matched.
    if state.exhausted:
        desc = "end of input"
    else:
        ws_state = skip_whitespace()(state).state
        desc     = (
            f"unexpected character {state.source[ws_state.pos]!r}"
            if not ws_state.exhausted
            else "end of input"
        )
    return ParseResult(
        False,
        error=f"Expected a number, variable, or '(', got {desc}",
        error_pos=state.pos,
    )


# ------------------------------------------------------------------
# Public API
# ------------------------------------------------------------------

def parse(source: str) -> Expr:
    """Parse an arithmetic expression string into an Expr tree.

    Supports:
        - Numeric literals: ``42``, ``3.14``
        - Variables: ``price``, ``x_1``
        - Binary operators (with standard precedence): ``+  -  *  /``
        - Unary negation: ``-x``
        - Functions: ``sqrt(...)``, ``log(...)``, ``abs(...)``
        - Parentheses: ``(a + b) * c``

    Args:
        source: The arithmetic expression string to parse.

    Returns:
        An Expr tree that can be validated and evaluated.

    Raises:
        ParseError: If *source* is not a valid expression.  The error
                    message includes the source string and a ``^``
                    pointer to the character where parsing failed.

    Example::

        >>> parse("(price - discount) / quantity")
        ((price - discount) / quantity)

        >>> parse("sqrt(x * x + y * y)")
        sqrt(((x * x) + (y * y)))

        >>> parse("2 + * 3")
        ParseError: Expected a number, variable, or '(', got '*'
          2 + * 3
              ^
    """
    state = ParseState(source)

    # Skip any leading whitespace before the expression.
    ws_result = skip_whitespace()(state)
    result    = _parse_expr(ws_result.state)

    if not result.success:
        pointer = " " * result.error_pos + "^"
        raise ParseError(
            f"Parse error at position {result.error_pos}: {result.error}",
            position=result.error_pos,
            source=source,
        )

    # Ensure we consumed the entire input (no trailing garbage).
    trailing = skip_whitespace()(result.state)
    if not trailing.state.exhausted:
        pos     = trailing.state.pos
        got     = source[pos]
        pointer = " " * pos + "^"
        raise ParseError(
            f"Unexpected character {got!r} at position {pos}",
            position=pos,
            source=source,
        )

    return result.value
