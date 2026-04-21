"""
Example 3 — Query filter / scoring pipeline.

Demonstrates the framework in a data-pipeline domain.  A product
catalogue is scored by the formula:

    score = (revenue - cost) / cost * weight
              + (rating / 5.0) * (1 - weight)

Records with invalid data (zero cost, missing fields) are rejected
before any score is written, preventing corrupt entries in the output.

This mirrors real ETL (Extract-Transform-Load) patterns where partial
writes are unacceptable.

Run::

    python -m symbolic_expr.examples.query_filter
"""

from symbolic_expr.core.nodes import Var


def run() -> None:
    """Execute the product scoring example and print results to stdout."""
    revenue = Var("revenue")
    cost    = Var("cost")
    rating  = Var("rating")
    weight  = Var("weight")

    # score = margin * weight + normalised_rating * (1 - weight)
    margin     = (revenue - cost) / cost
    norm_rating = rating / 5.0
    score      = margin * weight + norm_rating * (1 - weight)

    print("=" * 60)
    print("Example 3: Product Scoring Pipeline")
    print(f"  formula : {score}")
    print("=" * 60)

    products = [
        {
            "name": "Widget A",
            "revenue": 200.0, "cost": 80.0,
            "rating": 4.5,    "weight": 0.7,
        },
        {
            "name": "Widget B",           # cost = 0 => div/0 in margin
            "revenue": 150.0, "cost": 0.0,
            "rating": 3.0,    "weight": 0.5,
        },
        {
            "name": "Widget C",
            "revenue": 500.0, "cost": 300.0,
            "rating": 4.8,    "weight": 0.6,
        },
        {
            "name": "Widget D",           # missing 'rating'
            "revenue": 120.0, "cost": 60.0,
            "weight": 0.4,
        },
    ]

    # Strip 'name' for the framework (it only knows numeric envs).
    envs = [
        {k: v for k, v in p.items() if k != "name"}
        for p in products
    ]

    print("\nPre-flight batch validation:")
    failures = score.validate_batch(envs)
    bad = {idx for idx, _ in failures}

    if failures:
        for idx, err in failures:
            print(f"  {products[idx]['name']}: {err}")
    else:
        print("  All products valid.")

    print("\nScores for valid products:")
    for idx, (env, product) in enumerate(zip(envs, products)):
        if idx in bad:
            continue
        result = score.evaluate(env)
        print(f"  {product['name']:<12}  score = {result:.4f}")


if __name__ == "__main__":
    run()
