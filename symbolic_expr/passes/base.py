"""
Base class for all expression tree passes.

A *pass* is a single traversal of an expression tree that performs
some analysis or transformation.  The visitor dispatch pattern is used:
``visit()`` inspects the node type and calls the matching ``visit_*``
method.

To define a custom pass, subclass ``ExprPass`` and override the
``visit_*`` methods for the node types you care about.

Example — counting Var nodes::

    from symbolic_expr.passes.base import ExprPass
    from symbolic_expr.core.nodes import Var, Const, BinOp, UnaryOp

    class VarCountPass(ExprPass):
        \"\"\"Counts the number of distinct variable references in a tree.\"\"\"

        def __init__(self):
            self.count = 0

        def visit_Var(self, node, **kwargs):
            self.count += 1
            return node

    counter = VarCountPass()
    formula.apply_pass(counter)
    print(counter.count)
"""

from __future__ import annotations

from symbolic_expr.core.expr import Expr
from symbolic_expr.core.nodes import Var, Const, BinOp, UnaryOp


class ExprPass:
    """Abstract base class for all expression tree passes.

    Subclass this and override ``visit_Var``, ``visit_Const``,
    ``visit_BinOp``, and/or ``visit_UnaryOp`` to implement custom
    analyses or transformations.

    The ``run()`` method is the public entry point.  It delegates to
    ``visit()``, which dispatches to the correct ``visit_*`` method
    based on the runtime type of the node.
    """

    def run(self, node: Expr, *args, **kwargs):
        """Run this pass on *node* and return the result.

        Args:
            node:     The root expression node to process.
            *args:    Forwarded to every ``visit_*`` call.
            **kwargs: Forwarded to every ``visit_*`` call.

        Returns:
            Whatever the matching ``visit_*`` method returns.
        """
        return self.visit(node, *args, **kwargs)

    def visit(self, node: Expr, *args, **kwargs):
        """Dispatch to ``visit_<ClassName>`` for *node*.

        Args:
            node: An expression node.

        Returns:
            The result of the matching ``visit_*`` method.

        Raises:
            NotImplementedError: If no handler exists and
                ``visit_default`` is not overridden.
        """
        method_name = f"visit_{type(node).__name__}"
        handler = getattr(self, method_name, self.visit_default)
        return handler(node, *args, **kwargs)

    def visit_default(self, node: Expr, *args, **kwargs):
        """Fallback handler invoked for unrecognised node types.

        Override this to silently handle unknown nodes, or leave as-is
        to raise on unexpected node types.

        Raises:
            NotImplementedError: Always, unless overridden.
        """
        raise NotImplementedError(
            f"{type(self).__name__} has no handler for node type "
            f"{type(node).__name__}.  Override visit_{type(node).__name__} "
            f"or visit_default."
        )

    # ------------------------------------------------------------------
    # Default pass-through implementations
    # Subclasses override only the methods they need.
    # ------------------------------------------------------------------

    def visit_Var(self, node: Var, *args, **kwargs):
        """Visit a Var node.  Default: return node unchanged."""
        return node

    def visit_Const(self, node: Const, *args, **kwargs):
        """Visit a Const node.  Default: return node unchanged."""
        return node

    def visit_BinOp(self, node: BinOp, *args, **kwargs):
        """Visit a BinOp node.  Default: return node unchanged."""
        return node

    def visit_UnaryOp(self, node: UnaryOp, *args, **kwargs):
        """Visit a UnaryOp node.  Default: return node unchanged."""
        return node
