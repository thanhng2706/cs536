"""
Base class for all symbolic expressions.

Operator overloading on Expr lets users write natural Python arithmetic
to build expression trees instead of manually constructing node objects.

Example::

    from symbolic_expr.core.nodes import Var
    price    = Var("price")
    discount = Var("discount")
    quantity = Var("quantity")
    formula  = (price - discount) / quantity   # builds an AST, no math yet
"""

from __future__ import annotations

from typing import Any, Dict, List, Tuple


class Expr:
    """Abstract base class for all symbolic expression nodes.

    Every node type (Var, Const, BinOp, UnaryOp) inherits from this class.
    Arithmetic operators are overloaded so that combining two Expr objects
    produces a new Expr tree rather than performing immediate computation.
    """

    # ------------------------------------------------------------------
    # Operator overloading — builds the AST
    # ------------------------------------------------------------------

    def __add__(self, other: Any) -> "Expr":
        from symbolic_expr.core.nodes import BinOp, Const
        rhs = other if isinstance(other, Expr) else Const(other)
        return BinOp("+", self, rhs)

    def __radd__(self, other: Any) -> "Expr":
        from symbolic_expr.core.nodes import BinOp, Const
        lhs = other if isinstance(other, Expr) else Const(other)
        return BinOp("+", lhs, self)

    def __sub__(self, other: Any) -> "Expr":
        from symbolic_expr.core.nodes import BinOp, Const
        rhs = other if isinstance(other, Expr) else Const(other)
        return BinOp("-", self, rhs)

    def __rsub__(self, other: Any) -> "Expr":
        from symbolic_expr.core.nodes import BinOp, Const
        lhs = other if isinstance(other, Expr) else Const(other)
        return BinOp("-", lhs, self)

    def __mul__(self, other: Any) -> "Expr":
        from symbolic_expr.core.nodes import BinOp, Const
        rhs = other if isinstance(other, Expr) else Const(other)
        return BinOp("*", self, rhs)

    def __rmul__(self, other: Any) -> "Expr":
        from symbolic_expr.core.nodes import BinOp, Const
        lhs = other if isinstance(other, Expr) else Const(other)
        return BinOp("*", lhs, self)

    def __truediv__(self, other: Any) -> "Expr":
        from symbolic_expr.core.nodes import BinOp, Const
        rhs = other if isinstance(other, Expr) else Const(other)
        return BinOp("/", self, rhs)

    def __rtruediv__(self, other: Any) -> "Expr":
        from symbolic_expr.core.nodes import BinOp, Const
        lhs = other if isinstance(other, Expr) else Const(other)
        return BinOp("/", lhs, self)

    def __neg__(self) -> "Expr":
        from symbolic_expr.core.nodes import UnaryOp
        return UnaryOp("neg", self)

    # ------------------------------------------------------------------
    # High-level evaluation API
    # ------------------------------------------------------------------

    def evaluate(self, env: Dict[str, Any]) -> float:
        """Validate, then evaluate the expression against *env*.

        Validation runs first so that no partial side effects occur if
        the expression is invalid for the provided data.

        Args:
            env: A mapping from variable names to numeric values.

        Returns:
            The numeric result of evaluating the expression.

        Raises:
            ValidationError: If any validation check fails.

        Example::

            expr = (Var("x") + 1) / Var("y")
            expr.evaluate({"x": 9, "y": 2})  # => 5.0
        """
        from symbolic_expr.passes.validation import ValidationPass
        from symbolic_expr.passes.evaluation import EvaluationPass

        errors = ValidationPass().run(self, env)
        if errors:
            raise errors[0]
        return EvaluationPass().run(self, env)

    def validate(self, env: Dict[str, Any]) -> List:
        """Return a list of ValidationError objects for *env*.

        An empty list means the expression is safe to evaluate.

        Args:
            env: A mapping from variable names to numeric values.

        Returns:
            A (possibly empty) list of ValidationError instances.
        """
        from symbolic_expr.passes.validation import ValidationPass
        return ValidationPass().run(self, env)

    def validate_batch(
        self, envs: List[Dict[str, Any]]
    ) -> List[Tuple[int, Any]]:
        """Pre-flight validate against every environment in *envs*.

        All environments are checked before any evaluation occurs,
        so no computation is performed if even one input is invalid.
        This directly addresses the partial-side-effects problem: callers
        can inspect failures and abort the entire batch before touching
        databases, APIs, or other stateful systems.

        Args:
            envs: A list of environment dicts to validate.

        Returns:
            A list of ``(index, error)`` tuples for every failure found.
            An empty list means all inputs are valid.

        Example::

            failures = formula.validate_batch(orders)
            if failures:
                for idx, err in failures:
                    logger.error("Order #%d invalid: %s", idx, err)
            else:
                db.bulk_insert(formula.evaluate_batch(orders))
        """
        failures: List[Tuple[int, Any]] = []
        for index, env in enumerate(envs):
            for error in self.validate(env):
                failures.append((index, error))
        return failures

    def evaluate_batch(self, envs: List[Dict[str, Any]]) -> List[float]:
        """Validate all inputs, then evaluate each one.

        Raises on the first detected failure so evaluation never begins
        with invalid data.

        Args:
            envs: A list of environment dicts.

        Returns:
            A list of numeric results in the same order as *envs*.

        Raises:
            ValidationError: If any environment fails validation.
        """
        failures = self.validate_batch(envs)
        if failures:
            _, first_error = failures[0]
            raise first_error
        from symbolic_expr.passes.evaluation import EvaluationPass
        evaluator = EvaluationPass()
        return [evaluator.run(self, env) for env in envs]

    def simplify(self) -> "Expr":
        """Return a new expression with algebraic simplifications applied.

        Simplifications are applied bottom-up.  Examples::

            (x * 1) => x
            (x - x) => 0
            (0 + x) => x
            (3 + 4) => 7   # constant folding

        Returns:
            A simplified Expr (may be the same object if no rules applied).
        """
        from symbolic_expr.passes.simplification import SimplificationPass
        return SimplificationPass().run(self)

    def apply_pass(self, pass_instance: Any, *args: Any, **kwargs: Any) -> Any:
        """Apply a custom pass to this expression tree.

        This is the primary extension point.  Users subclass
        ``ExprPass``, implement ``visit_*`` methods for the node types
        they care about, then call this method to run their pass.

        Args:
            pass_instance: An instance of ExprPass or any subclass.
            *args: Forwarded to ``pass_instance.run()``.
            **kwargs: Forwarded to ``pass_instance.run()``.

        Returns:
            Whatever ``pass_instance.run(self, ...)`` returns.

        Example::

            collector = VariableCollectorPass()
            formula.apply_pass(collector)
            print(collector.variables)   # {'price', 'discount', 'quantity'}
        """
        return pass_instance.run(self, *args, **kwargs)

    # ------------------------------------------------------------------
    # String representation
    # ------------------------------------------------------------------

    def _to_str(self) -> str:
        """Return a human-readable string for this node.  Override in subclasses."""
        raise NotImplementedError

    def __repr__(self) -> str:
        return self._to_str()
