"""
Validation pass: checks an expression for runtime errors before evaluation.

All errors are *collected* (not raised immediately) so the caller
receives a complete list of every problem in a single call.  This is
what makes batch pre-flight checking possible — no computation occurs
until every input row has been cleared.

Checks performed:
    - **UndefinedVariableError** — a Var name is absent from the environment.
    - **DivisionByZeroError**    — the denominator of ``/`` evaluates to zero.
    - **DomainError**            — ``sqrt`` applied to a negative number, or
                                   ``log`` applied to zero or a negative number.

Example::

    errors = ValidationPass().run(formula, env)
    if not errors:
        result = EvaluationPass().run(formula, env)
"""

from typing import Any, Dict, List

from symbolic_expr.core.nodes import Var, Const, BinOp, UnaryOp
from symbolic_expr.core.errors import (
    ValidationError,
    UndefinedVariableError,
    DivisionByZeroError,
    DomainError,
)
from symbolic_expr.passes.base import ExprPass
from symbolic_expr.passes.evaluation import EvaluationPass


class ValidationPass(ExprPass):
    """Collects all validation errors for an expression and environment.

    The pass traverses the tree depth-first.  Division-by-zero and
    domain checks are only attempted when the relevant sub-tree has no
    prior errors, since evaluating a sub-tree with undefined variables
    would itself raise an exception.
    """

    def run(self, node, env: Dict[str, Any]) -> List[ValidationError]:
        """Run all validation checks on *node* against *env*.

        Args:
            node: The root expression node.
            env:  Mapping from variable names to numeric values.

        Returns:
            A list of ValidationError instances.  Empty means valid.
        """
        self._errors: List[ValidationError] = []
        self._env    = env
        self._eval   = EvaluationPass()
        self.visit(node, env)
        return self._errors

    # ------------------------------------------------------------------
    # Visitor methods
    # ------------------------------------------------------------------

    def visit_Var(self, node: Var, env: Dict[str, Any]) -> None:
        """Check that the variable name exists in the environment."""
        if node.name not in env:
            self._errors.append(
                UndefinedVariableError(
                    f"Undefined variable '{node.name}': it is not present "
                    f"in the provided environment.  "
                    f"Available names: {sorted(env.keys()) or '(none)'}.",
                    node=node,
                    variable=node.name,
                )
            )

    def visit_Const(self, node: Const, env: Dict[str, Any]) -> None:
        """Constants are always valid; nothing to check."""

    def visit_BinOp(self, node: BinOp, env: Dict[str, Any]) -> None:
        """Validate children, then check for division by zero."""
        errors_before = len(self._errors)
        self.visit(node.left,  env)
        self.visit(node.right, env)

        if node.op != "/":
            return

        # Only check denominator if no new errors came from children.
        # (Evaluating a sub-tree with undefined variables would itself
        # raise a KeyError, which would be confusing.)
        if len(self._errors) != errors_before:
            return

        try:
            denom = self._eval.run(node.right, env)
        except Exception:
            return  # child errors already captured above

        if denom == 0:
            self._errors.append(
                DivisionByZeroError(
                    f"Division by zero: the denominator "
                    f"'{node.right}' evaluates to 0 "
                    f"for the given environment.",
                    node=node,
                )
            )

    def visit_UnaryOp(self, node: UnaryOp, env: Dict[str, Any]) -> None:
        """Validate the operand, then check function domain constraints."""
        errors_before = len(self._errors)
        self.visit(node.operand, env)

        if node.op not in {"sqrt", "log"}:
            return  # abs and neg have no domain restrictions

        if len(self._errors) != errors_before:
            return  # operand already has errors; skip further checks

        try:
            value = self._eval.run(node.operand, env)
        except Exception:
            return

        if node.op == "sqrt" and value < 0:
            self._errors.append(
                DomainError(
                    f"Domain error: sqrt requires a non-negative argument, "
                    f"but '{node.operand}' evaluates to {value}.",
                    node=node,
                )
            )
        elif node.op == "log" and value <= 0:
            self._errors.append(
                DomainError(
                    f"Domain error: log requires a strictly positive "
                    f"argument, but '{node.operand}' evaluates to {value}.",
                    node=node,
                )
            )
