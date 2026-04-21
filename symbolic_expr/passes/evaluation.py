"""
Evaluation pass: computes a numeric value from a symbolic expression.

This pass assumes the expression has *already been validated*.  Calling
it on an unvalidated expression may raise raw Python exceptions (e.g.
ZeroDivisionError) instead of descriptive ValidationError messages.

Prefer the high-level ``Expr.evaluate()`` and ``Expr.evaluate_batch()``
methods, which run ``ValidationPass`` before this pass.

Example::

    from symbolic_expr.passes.evaluation import EvaluationPass

    evaluator = EvaluationPass()
    result = evaluator.run(expr, {"x": 5, "y": 2})
"""

import math
from typing import Any, Dict

from symbolic_expr.core.nodes import Var, Const, BinOp, UnaryOp
from symbolic_expr.passes.base import ExprPass


_BINARY_OPS = {
    "+": lambda a, b: a + b,
    "-": lambda a, b: a - b,
    "*": lambda a, b: a * b,
    "/": lambda a, b: a / b,
}

_UNARY_OPS = {
    "sqrt": math.sqrt,
    "log":  math.log,
    "abs":  abs,
    "neg":  lambda x: -x,
}


class EvaluationPass(ExprPass):
    """Evaluates a validated expression tree to a single float.

    The pass recurses depth-first, evaluating leaves first and
    combining results back up to the root.
    """

    def run(self, node, env: Dict[str, Any]) -> float:
        """Evaluate *node* with variable bindings from *env*.

        Args:
            node: The root expression node.
            env:  Mapping from variable names to numeric values.

        Returns:
            The numeric result as a Python float.
        """
        return self.visit(node, env)

    def visit_Var(self, node: Var, env: Dict[str, Any]) -> float:
        """Return the numeric value bound to this variable in *env*."""
        return float(env[node.name])

    def visit_Const(self, node: Const, env: Dict[str, Any]) -> float:
        """Return the constant's stored value."""
        return node.value

    def visit_BinOp(self, node: BinOp, env: Dict[str, Any]) -> float:
        """Recursively evaluate children, then apply the operator."""
        left  = self.visit(node.left,  env)
        right = self.visit(node.right, env)
        return _BINARY_OPS[node.op](left, right)

    def visit_UnaryOp(self, node: UnaryOp, env: Dict[str, Any]) -> float:
        """Recursively evaluate the operand, then apply the function."""
        value = self.visit(node.operand, env)
        return _UNARY_OPS[node.op](value)
