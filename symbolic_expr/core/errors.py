"""
Custom exceptions for the symbolic expression framework.

All framework-specific errors inherit from SymbolicError so callers
can catch the whole family with a single except clause if needed.
"""


class SymbolicError(Exception):
    """Base class for all symbolic expression framework errors."""


class ValidationError(SymbolicError):
    """Raised when an expression fails pre-evaluation validation.

    Attributes:
        node: The AST node where the error was detected.
        variable: The variable name involved (if applicable).
    """

    def __init__(self, message: str, node=None, variable: str = None):
        super().__init__(message)
        self.node = node
        self.variable = variable


class UndefinedVariableError(ValidationError):
    """Raised when a Var node references a name absent from the environment."""


class DivisionByZeroError(ValidationError):
    """Raised when the denominator of a division evaluates to zero."""


class DomainError(ValidationError):
    """Raised when a function is applied outside its mathematical domain.

    Examples: sqrt of a negative number, log of zero or a negative number.
    """


class ParseError(SymbolicError):
    """Raised when an expression string cannot be parsed.

    Attributes:
        position: The character index in *source* where parsing failed.
        source: The original input string.
    """

    def __init__(
        self,
        message: str,
        position: int = None,
        source: str = None,
    ):
        super().__init__(message)
        self.position = position
        self.source = source

    def __str__(self) -> str:
        base = super().__str__()
        if self.source is not None and self.position is not None:
            pointer = " " * self.position + "^"
            return f"{base}\n  {self.source}\n  {pointer}"
        return base
