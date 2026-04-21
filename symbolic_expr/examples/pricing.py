"""
Example 1 — Pricing formula engine.

Demonstrates the core motivation from the proposal: an e-commerce
engine that must evaluate ``(price - discount) / quantity`` for a
batch of orders.  If any order is invalid (e.g. quantity = 0), the
system must abort the *entire* batch before any database write occurs.

Without this framework a division-by-zero would crash mid-batch,
leaving some orders written and others not.  The framework's
``validate_batch`` pre-flight check prevents that.

Run::

    python -m symbolic_expr.examples.pricing
"""

from symbolic_expr.core.nodes import Var


def run() -> None:
    """Execute the pricing example and print results to stdout."""
    price    = Var("price")
    discount = Var("discount")
    quantity = Var("quantity")

    # Build the formula once — no arithmetic performed yet.
    formula = (price - discount) / quantity

    print("=" * 55)
    print("Example 1: Pricing Formula")
    print(f"  formula : {formula}")
    print("=" * 55)

    orders = [
        {"price": 100.0, "discount": 20.0, "quantity": 4},
        {"price":  50.0, "discount": 10.0, "quantity": 0},   # div/0
        {"price": 200.0, "discount": 30.0, "quantity": 5},
        {"price":  80.0, "discount": 80.0, "quantity": 2},
    ]

    # --- Step 1: pre-flight batch validation ---
    print("\nStep 1  Pre-flight validation (no side effects yet)")
    failures = formula.validate_batch(orders)

    if failures:
        print(f"  {len(failures)} invalid order(s) found — aborting batch:")
        for idx, error in failures:
            print(f"    order #{idx}: {error}")
    else:
        print("  All orders valid.")

    # --- Step 2: evaluate only the clean orders ---
    print("\nStep 2  Evaluate valid orders only")
    bad_indices = {idx for idx, _ in failures}
    valid_orders = [
        (i, o) for i, o in enumerate(orders) if i not in bad_indices
    ]
    for idx, env in valid_orders:
        result = formula.evaluate(env)
        print(f"  order #{idx}: unit price = {result:.2f}")

    # --- Step 3: simplification demo ---
    print("\nStep 3  Simplification pass")
    from symbolic_expr.core.nodes import Const
    verbose = ((price - discount) * Const(1)) / (quantity + Const(0))
    simplified = verbose.simplify()
    print(f"  before : {verbose}")
    print(f"  after  : {simplified}")


if __name__ == "__main__":
    run()
