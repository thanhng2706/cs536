"""
Simplification pass: rewrites an expression tree using algebraic identities.

Simplification is *bottom-up*: children are simplified before the parent
rule is applied.  Both constant folding and symbolic identity rewriting
are performed in the same pass.

Algebraic identity rules applied:

    x + 0    =>  x          0 + x    =>  x
    x - 0    =>  x          x - x    =>  0
    x * 1    =>  x          1 * x    =>  x
    x * 0    =>  0          0 * x    =>  0
    x / 1    =>  x          0 / x    =>  0
    c1 op c2 =>  c3         (constant folding)
    f(c)     =>  c3         (constant folding for unary ops)

The pass returns a *new* expression; the original tree is unchanged.

Example::

    from symbolic_expr.passes.simplification import SimplificationPass

    x = Var("x")
    simplified = SimplificationPass().run((x * 1) + (x - x))
    # => Var("x")   (first x*1 => x, then x-x => 0, then x+0 => x)
"""

import math
from typing import Callable

from symbolic_expr.core.expr import Expr
from symbolic_expr.core.nodes import Var, Const, BinOp, UnaryOp
from symbolic_expr.passes.base import ExprPass


_UNARY_FOLD_OPS: dict = {
    "sqrt": math.sqrt,
    "log":  math.log,
    "abs":  abs,
    "neg":  lambda v: -v,
}

_BINARY_FOLD_OPS: dict = {
    "+": lambda a, b: a + b,
    "-": lambda a, b: a - b,
    "*": lambda a, b: a * b,
    "/": lambda a, b: a / b,
}


def _is_zero(node: Expr) -> bool:
    """Return True if *node* is a Const with value 0."""
    return isinstance(node, Const) and node.value == 0.0


def _is_one(node: Expr) -> bool:
    """Return True if *node* is a Const with value 1."""
    return isinstance(node, Const) and node.value == 1.0


def _same_repr(a: Expr, b: Expr) -> bool:
    """Return True if *a* and *b* have identical string representations.

    This is a lightweight structural-equality check.  Two sub-trees
    with the same repr are guaranteed to be structurally equivalent
    (same operator, same operands, same constants).
    """
    return repr(a) == repr(b)


class SimplificationPass(ExprPass):
    """Applies algebraic simplification rules to an expression tree.

    Returns a new, potentially simpler Expr.  The original is unchanged.
    """

    def run(self, node: Expr) -> Expr:
        """Return a simplified copy of *node*.

        Args:
            node: The root of the expression tree to simplify.

        Returns:
            A new Expr with all applicable simplification rules applied.
        """
        return self.visit(node)

    def visit_Var(self, node: Var) -> Expr:
        """Variables cannot be simplified; return unchanged."""
        return node

    def visit_Const(self, node: Const) -> Expr:
        """Constants cannot be simplified; return unchanged."""
        return node

    def visit_UnaryOp(self, node: UnaryOp) -> Expr:
        """Simplify the operand, then attempt constant folding."""
        operand = self.visit(node.operand)
        if isinstance(operand, Const):
            try:
                return Const(_UNARY_FOLD_OPS[node.op](operand.value))
            except (ValueError, ZeroDivisionError):
                pass  # Domain error — leave as-is; validation will catch it
        return UnaryOp(node.op, operand)

    def visit_BinOp(self, node: BinOp) -> Expr:
        """Simplify children bottom-up, then apply identity rules."""
        left  = self.visit(node.left)
        right = self.visit(node.right)

        # Constant folding: both sides collapsed to concrete numbers.
        if isinstance(left, Const) and isinstance(right, Const):
            return self._fold(node.op, left.value, right.value)

        return self._apply_identity(node.op, left, right)

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _fold(self, op: str, left_val: float, right_val: float) -> Expr:
        """Attempt to fold two constant values into a single Const."""
        try:
            return Const(_BINARY_FOLD_OPS[op](left_val, right_val))
        except ZeroDivisionError:
            # Division by a literal zero — leave for validation to report.
            return BinOp(op, Const(left_val), Const(right_val))

    def _apply_identity(self, op: str, left: Expr, right: Expr) -> Expr:
        """Apply algebraic identity rewrites for operator *op*."""
        if op == "+":
            if _is_zero(left):  return right
            if _is_zero(right): return left

        elif op == "-":
            if _is_zero(right):        return left
            if _same_repr(left, right): return Const(0)

        elif op == "*":
            if _is_zero(left) or _is_zero(right): return Const(0)
            if _is_one(left):  return right
            if _is_one(right): return left

        elif op == "/":
            if _is_zero(left): return Const(0)
            if _is_one(right): return left

        return BinOp(op, left, right)
