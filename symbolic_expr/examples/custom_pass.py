"""
Example 4 — Defining and using custom passes (extension API).

This example directly addresses the professor's feedback:
"I am interested to see what is the interface for the user to extend
the framework, like defining their own validation and evaluation
function in other domains."

Two custom passes are shown:

1. ``VariableCollectorPass``  — collects every variable name in a tree.
2. ``DivisionDepthPass``      — counts how deeply divisions are nested,
                                useful for detecting numerically unstable
                                formulas.

Both passes are implemented by subclassing ``ExprPass`` and overriding
``visit_*`` methods.  They are applied via ``Expr.apply_pass()``.

Run::

    python -m symbolic_expr.examples.custom_pass
"""

from symbolic_expr.core.nodes import Var, Const, BinOp, UnaryOp
from symbolic_expr.passes.base import ExprPass


# ------------------------------------------------------------------
# Custom pass 1: collect all variable names
# ------------------------------------------------------------------

class VariableCollectorPass(ExprPass):
    """Collects the names of every Var node in an expression tree.

    This is useful for verifying that all required variables are
    present in an environment before attempting evaluation.

    Attributes:
        variables: The set of variable names found after ``run()``.

    Example::

        collector = VariableCollectorPass()
        formula.apply_pass(collector)
        missing = collector.variables - set(env.keys())
        if missing:
            raise ValueError(f"Missing variables: {missing}")
    """

    def __init__(self):
        """Initialise with an empty variable set."""
        self.variables: set = set()

    def visit_Var(self, node: Var) -> Var:
        """Record the variable name and return the node unchanged."""
        self.variables.add(node.name)
        return node

    def visit_Const(self, node: Const) -> Const:
        """Constants have no variable name; return unchanged."""
        return node

    def visit_BinOp(self, node: BinOp) -> BinOp:
        """Recurse into both children."""
        self.visit(node.left)
        self.visit(node.right)
        return node

    def visit_UnaryOp(self, node: UnaryOp) -> UnaryOp:
        """Recurse into the operand."""
        self.visit(node.operand)
        return node


# ------------------------------------------------------------------
# Custom pass 2: measure division nesting depth
# ------------------------------------------------------------------

class DivisionDepthPass(ExprPass):
    """Measures the maximum nesting depth of division operations.

    Deeply nested divisions can amplify floating-point rounding errors.
    This pass provides a simple static metric that pipeline designers
    can use to warn about potentially unstable formulas.

    Attributes:
        max_depth: The deepest division nesting found after ``run()``.

    Example::

        depth_pass = DivisionDepthPass()
        formula.apply_pass(depth_pass)
        if depth_pass.max_depth > 2:
            warnings.warn("Deeply nested divisions detected.")
    """

    def __init__(self):
        """Initialise depth counters."""
        self.max_depth:      int = 0
        self._current_depth: int = 0

    def visit_Var(self, node: Var) -> Var:
        return node

    def visit_Const(self, node: Const) -> Const:
        return node

    def visit_BinOp(self, node: BinOp) -> BinOp:
        """Increment depth counter around '/' nodes."""
        if node.op == "/":
            self._current_depth += 1
            self.max_depth = max(self.max_depth, self._current_depth)

        self.visit(node.left)
        self.visit(node.right)

        if node.op == "/":
            self._current_depth -= 1
        return node

    def visit_UnaryOp(self, node: UnaryOp) -> UnaryOp:
        self.visit(node.operand)
        return node


# ------------------------------------------------------------------
# Demo
# ------------------------------------------------------------------

def run() -> None:
    """Demonstrate both custom passes on several example expressions."""
    price    = Var("price")
    discount = Var("discount")
    quantity = Var("quantity")
    formula  = (price - discount) / quantity

    print("=" * 55)
    print("Example 4: Custom Extension Passes")
    print("=" * 55)

    # --- VariableCollectorPass ---
    print(f"\nExpression: {formula}")

    collector = VariableCollectorPass()
    formula.apply_pass(collector)
    print(f"Variables : {collector.variables}")

    # --- DivisionDepthPass ---
    depth = DivisionDepthPass()
    formula.apply_pass(depth)
    print(f"Max division depth: {depth.max_depth}")

    # Nested example: (a / b) / (c / d)
    a, b, c, d = Var("a"), Var("b"), Var("c"), Var("d")
    nested = (a / b) / (c / d)

    print(f"\nNested formula : {nested}")

    depth2 = DivisionDepthPass()
    nested.apply_pass(depth2)
    print(f"Max division depth: {depth2.max_depth}")
    if depth2.max_depth > 1:
        print("  Warning: deeply nested divisions — check numerical stability.")

    collector2 = VariableCollectorPass()
    nested.apply_pass(collector2)
    print(f"Variables : {collector2.variables}")

    # --- Composition: two passes in sequence ---
    print("\nComposing passes: collect variables then check depth")
    col = VariableCollectorPass()
    dep = DivisionDepthPass()
    nested.apply_pass(col)
    nested.apply_pass(dep)
    print(f"  variables={col.variables}, max_depth={dep.max_depth}")


if __name__ == "__main__":
    run()
