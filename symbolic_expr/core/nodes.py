"""
Concrete AST node types for the symbolic expression framework.

The class hierarchy follows the Composite design pattern:

    Expr  (abstract base — see expr.py)
    ├── Var      — a named symbolic variable
    ├── Const    — a numeric constant
    ├── BinOp    — a binary arithmetic operation (+, -, *, /)
    └── UnaryOp  — a unary mathematical function (sqrt, log, abs, neg)

Convenience functions sqrt(), log(), and absolute() are provided so
that users do not have to import UnaryOp directly.

Example::

    from symbolic_expr.core.nodes import Var, sqrt, log

    x   = Var("x")
    y   = Var("y")
    snr = 10 * log(x / y)
"""

import math

from symbolic_expr.core.expr import Expr


BINARY_OPS = frozenset({"+", "-", "*", "/"})
UNARY_OPS  = frozenset({"sqrt", "log", "abs", "neg"})


class Var(Expr):
    """A named symbolic variable.

    The variable's value is supplied at evaluation time via an environment
    dictionary.  No computation occurs at construction time.

    Attributes:
        name: The variable name.

    Example::

        price = Var("price")
        (price * 2).evaluate({"price": 50})  # => 100.0
    """

    def __init__(self, name: str):
        """Initialise a Var node.

        Args:
            name: A non-empty string identifier for the variable.

        Raises:
            ValueError: If *name* is empty or not a string.
        """
        if not isinstance(name, str) or not name:
            raise ValueError(
                "Variable name must be a non-empty string, "
                f"got {name!r}."
            )
        self.name = name

    def _to_str(self) -> str:
        return self.name


class Const(Expr):
    """A numeric constant embedded in an expression tree.

    Attributes:
        value: The constant's floating-point value.

    Example::

        pi = Const(3.14159)
        (Var("r") * pi).evaluate({"r": 2})
    """

    def __init__(self, value: float):
        """Initialise a Const node.

        Args:
            value: An integer or float constant.

        Raises:
            TypeError: If *value* is not numeric.
        """
        if not isinstance(value, (int, float)):
            raise TypeError(
                "Const value must be an int or float, "
                f"got {type(value).__name__}."
            )
        self.value = float(value)

    def _to_str(self) -> str:
        # Display integers without a decimal point for readability.
        if self.value == int(self.value):
            return str(int(self.value))
        return str(self.value)


class BinOp(Expr):
    """A binary arithmetic operation between two sub-expressions.

    Supported operators: ``+``, ``-``, ``*``, ``/``

    Attributes:
        op:    The operator string.
        left:  The left-hand operand expression.
        right: The right-hand operand expression.

    Example::

        x = Var("x")
        y = Var("y")
        BinOp("+", x, y)   # same as x + y
    """

    def __init__(self, op: str, left: Expr, right: Expr):
        """Initialise a BinOp node.

        Args:
            op:    One of ``'+'``, ``'-'``, ``'*'``, ``'/'``.
            left:  Left-hand operand.
            right: Right-hand operand.

        Raises:
            ValueError: If *op* is not a supported operator.
        """
        if op not in BINARY_OPS:
            raise ValueError(
                f"Unsupported binary operator {op!r}. "
                f"Supported: {sorted(BINARY_OPS)}"
            )
        self.op    = op
        self.left  = left
        self.right = right

    def _to_str(self) -> str:
        return f"({self.left._to_str()} {self.op} {self.right._to_str()})"


class UnaryOp(Expr):
    """A unary mathematical function applied to a single sub-expression.

    Supported operations: ``sqrt``, ``log``, ``abs``, ``neg``

    Attributes:
        op:      The operation name.
        operand: The sub-expression the function is applied to.

    Example::

        x = Var("x")
        UnaryOp("sqrt", x)   # same as sqrt(x)
    """

    def __init__(self, op: str, operand: Expr):
        """Initialise a UnaryOp node.

        Args:
            op:      One of ``'sqrt'``, ``'log'``, ``'abs'``, ``'neg'``.
            operand: The expression to apply the operation to.

        Raises:
            ValueError: If *op* is not a supported operation.
        """
        if op not in UNARY_OPS:
            raise ValueError(
                f"Unsupported unary operation {op!r}. "
                f"Supported: {sorted(UNARY_OPS)}"
            )
        self.op      = op
        self.operand = operand

    def _to_str(self) -> str:
        if self.op == "neg":
            return f"(-{self.operand._to_str()})"
        return f"{self.op}({self.operand._to_str()})"


# ------------------------------------------------------------------
# Convenience constructors
# ------------------------------------------------------------------

def sqrt(expr: Expr) -> UnaryOp:
    """Return a UnaryOp node representing the square root of *expr*.

    Args:
        expr: The expression to take the square root of.

    Returns:
        ``UnaryOp("sqrt", expr)``
    """
    return UnaryOp("sqrt", expr)


def log(expr: Expr) -> UnaryOp:
    """Return a UnaryOp node representing the natural log of *expr*.

    Args:
        expr: The expression to take the logarithm of.

    Returns:
        ``UnaryOp("log", expr)``
    """
    return UnaryOp("log", expr)


def absolute(expr: Expr) -> UnaryOp:
    """Return a UnaryOp node representing the absolute value of *expr*.

    Args:
        expr: The expression to take the absolute value of.

    Returns:
        ``UnaryOp("abs", expr)``
    """
    return UnaryOp("abs", expr)
