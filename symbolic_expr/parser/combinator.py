"""
A minimal parser combinator library built from scratch.

A *parser* is a callable ``ParseState -> ParseResult``.
*Combinators* are higher-order functions that compose parsers into
larger parsers.

This library is self-contained and has no external dependencies.
Error messages include the exact character position where parsing
failed, with a ``^`` pointer rendered beneath the input string.

Public primitives
-----------------
    satisfy(pred, desc)     — consume one character matching pred
    literal(text)           — consume an exact string
    end_of_input()          — succeed only at end of string

Combinators
-----------
    sequence(*parsers)      — run parsers in order, collect results
    choice(*parsers)        — try parsers in order, return first success
    many(p)                 — zero-or-more repetitions
    many1(p)                — one-or-more repetitions
    fmap(p, func)           — transform the result of p with func
    optional(p, default)    — try p; return default on failure
    token(p)                — skip leading whitespace, then run p

Entry point
-----------
    run_parser(p, source)   — run p on source; raise ParseError on failure

Example::

    from symbolic_expr.parser.combinator import (
        satisfy, many1, fmap, run_parser
    )

    digits = many1(satisfy(str.isdigit, "digit"))
    number = fmap(digits, lambda ds: int("".join(ds)))
    run_parser(number, "123")  # => 123
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, List, Optional

from symbolic_expr.core.errors import ParseError


# Type alias — a parser is any callable from ParseState to ParseResult.
Parser = Callable[["ParseState"], "ParseResult"]


# ------------------------------------------------------------------
# State and result types
# ------------------------------------------------------------------

@dataclass(frozen=True)
class ParseState:
    """Immutable snapshot of the parser's position in the input string.

    Attributes:
        source: The complete input string being parsed.
        pos:    Current position (0-based character index).
    """

    source: str
    pos: int = 0

    @property
    def remaining(self) -> str:
        """The not-yet-consumed portion of *source*."""
        return self.source[self.pos:]

    @property
    def exhausted(self) -> bool:
        """True when all characters have been consumed."""
        return self.pos >= len(self.source)

    def advance(self, n: int) -> "ParseState":
        """Return a new ParseState with *pos* incremented by *n*."""
        return ParseState(self.source, self.pos + n)


@dataclass
class ParseResult:
    """The outcome of a parse attempt.

    Attributes:
        success:   True if the parse succeeded.
        value:     The parsed value (valid only when success is True).
        state:     The ParseState after parsing (valid only on success).
        error:     Human-readable failure description (on failure only).
        error_pos: Character index where the failure occurred.
    """

    success:   bool
    value:     Any               = None
    state:     Optional[ParseState] = None
    error:     str               = ""
    error_pos: int               = 0


# ------------------------------------------------------------------
# Primitive parsers
# ------------------------------------------------------------------

def satisfy(
    predicate: Callable[[str], bool],
    description: str = "character",
) -> Parser:
    """Consume one character that satisfies *predicate*.

    Args:
        predicate:   Returns True for accepted characters.
        description: Used in error messages when the character is rejected.

    Returns:
        A parser that consumes and returns one matching character.
    """
    def parser(state: ParseState) -> ParseResult:
        if state.exhausted:
            return ParseResult(
                False,
                error=f"Expected {description} but reached end of input",
                error_pos=state.pos,
            )
        ch = state.source[state.pos]
        if predicate(ch):
            return ParseResult(True, value=ch, state=state.advance(1))
        return ParseResult(
            False,
            error=f"Expected {description}, got {ch!r}",
            error_pos=state.pos,
        )
    return parser


def literal(text: str) -> Parser:
    """Consume the exact string *text*.

    Args:
        text: The string that must appear at the current position.

    Returns:
        A parser that succeeds and returns *text*, or fails.
    """
    def parser(state: ParseState) -> ParseResult:
        if state.source.startswith(text, state.pos):
            return ParseResult(
                True, value=text, state=state.advance(len(text))
            )
        end = state.pos + len(text)
        got = state.source[state.pos:end] or "end of input"
        return ParseResult(
            False,
            error=f"Expected {text!r}, got {got!r}",
            error_pos=state.pos,
        )
    return parser


def end_of_input() -> Parser:
    """Succeed only when all input has been consumed.

    Returns:
        A parser that succeeds with value ``None`` at end of input.
    """
    def parser(state: ParseState) -> ParseResult:
        if state.exhausted:
            return ParseResult(True, value=None, state=state)
        got = state.source[state.pos]
        return ParseResult(
            False,
            error=f"Expected end of input, got {got!r}",
            error_pos=state.pos,
        )
    return parser


# ------------------------------------------------------------------
# Combinators
# ------------------------------------------------------------------

def sequence(*parsers: Parser) -> Parser:
    """Run parsers in order and collect their results into a list.

    Fails immediately (and reports the error) if any parser fails.

    Args:
        *parsers: One or more parsers to chain together.

    Returns:
        A parser that returns a list of all parsed values.
    """
    def parser(state: ParseState) -> ParseResult:
        results: List[Any] = []
        current = state
        for p in parsers:
            result = p(current)
            if not result.success:
                return result
            results.append(result.value)
            current = result.state
        return ParseResult(True, value=results, state=current)
    return parser


def choice(*parsers: Parser) -> Parser:
    """Try each parser in order; return the first success.

    On total failure the error from the parser that consumed the
    most input is reported (longest-match heuristic), which produces
    more helpful diagnostics than always reporting the first failure.

    Args:
        *parsers: Alternative parsers to try.

    Returns:
        A parser that returns the first successful result.
    """
    def parser(state: ParseState) -> ParseResult:
        best = ParseResult(
            False,
            error="No alternative matched",
            error_pos=state.pos,
        )
        for p in parsers:
            result = p(state)
            if result.success:
                return result
            if result.error_pos >= best.error_pos:
                best = result
        return best
    return parser


def many(p: Parser) -> Parser:
    """Apply *p* zero or more times; always succeeds.

    Args:
        p: The parser to repeat.

    Returns:
        A parser that returns a (possibly empty) list of values.
    """
    def parser(state: ParseState) -> ParseResult:
        results: List[Any] = []
        current = state
        while True:
            result = p(current)
            if not result.success:
                break
            results.append(result.value)
            current = result.state
        return ParseResult(True, value=results, state=current)
    return parser


def many1(p: Parser) -> Parser:
    """Apply *p* one or more times; fails if *p* does not match at all.

    Args:
        p: The parser to repeat.

    Returns:
        A parser that returns a non-empty list of values.
    """
    def parser(state: ParseState) -> ParseResult:
        result = many(p)(state)
        if not result.value:
            inner = p(state)
            return ParseResult(
                False,
                error=inner.error or "Expected at least one match",
                error_pos=state.pos,
            )
        return result
    return parser


def fmap(p: Parser, func: Callable[[Any], Any]) -> Parser:
    """Transform the result of *p* by applying *func* to it.

    Args:
        p:    The base parser.
        func: A function applied to the parsed value on success.

    Returns:
        A parser whose result is ``func(p_result)``.
    """
    def parser(state: ParseState) -> ParseResult:
        result = p(state)
        if result.success:
            return ParseResult(
                True,
                value=func(result.value),
                state=result.state,
            )
        return result
    return parser


def optional(p: Parser, default: Any = None) -> Parser:
    """Try *p*; return *default* if it fails (always succeeds).

    Args:
        p:       The parser to try.
        default: Value returned when *p* fails.

    Returns:
        A parser that always succeeds.
    """
    def parser(state: ParseState) -> ParseResult:
        result = p(state)
        if result.success:
            return result
        return ParseResult(True, value=default, state=state)
    return parser


def skip_whitespace() -> Parser:
    """Consume zero or more whitespace characters; always succeeds."""
    return fmap(
        many(satisfy(str.isspace, "whitespace")),
        lambda _: None,
    )


def token(p: Parser) -> Parser:
    """Skip any leading whitespace, then run *p*.

    Args:
        p: The parser to run after whitespace is consumed.

    Returns:
        A whitespace-tolerant version of *p*.
    """
    def parser(state: ParseState) -> ParseResult:
        ws = skip_whitespace()(state)
        return p(ws.state)
    return parser


# ------------------------------------------------------------------
# Entry point
# ------------------------------------------------------------------

def run_parser(p: Parser, source: str) -> Any:
    """Run *p* on *source* and return the parsed value.

    Args:
        p:      The parser to run.
        source: The input string.

    Returns:
        The successfully parsed value.

    Raises:
        ParseError: If *p* fails, with a message that includes the
                    source string and a ``^`` pointer to the error site.

    Example::

        digits = many1(satisfy(str.isdigit, "digit"))
        run_parser(digits, "123")  # => ['1', '2', '3']
    """
    state = ParseState(source)
    result = p(state)
    if not result.success:
        pointer = " " * result.error_pos + "^"
        raise ParseError(
            f"Parse error: {result.error}",
            position=result.error_pos,
            source=source,
        )
    return result.value
