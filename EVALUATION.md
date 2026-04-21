# Evaluation Guide

## Prerequisites

Python 3.10 or later.  No external runtime dependencies — only
`pytest`, `hypothesis`, and `pytest-cov` are needed for testing.

```bash
pip install -r requirements.txt
```

---

## Installation

Install the package in editable mode from the project root:

```bash
pip install -e .
```

---

## Running the Examples

Each example is runnable as a module.  All output goes to stdout.

### Example 1 — Pricing formula (core motivation)

Builds `(price - discount) / quantity`, pre-flight validates a batch
of orders, rejects those with `quantity = 0`, and evaluates the rest.

```bash
python -m symbolic_expr.examples.pricing
```

Expected output (abbreviated):

```
Example 1: Pricing Formula
  formula : ((price - discount) / quantity)

Step 1  Pre-flight validation (no side effects yet)
  1 invalid order(s) found — aborting batch:
    order #1: Division by zero: the denominator 'quantity' evaluates to 0 ...

Step 2  Evaluate valid orders only
  order #0: unit price = 20.00
  order #2: unit price = 34.00
  order #3: unit price = 0.00

Step 3  Simplification pass
  before : ((((price - discount) * 1) / (quantity + 0)))
  after  : ((price - discount) / quantity)
```

---

### Example 2 — Scientific formula (SNR)

Demonstrates domain-error detection (`log(0)`, `log(negative)`,
division by zero) in a signal-processing context.

```bash
python -m symbolic_expr.examples.scientific
```

---

### Example 3 — Query filter / product scoring pipeline

Shows the framework applied to an ETL scoring pipeline.
Records with missing fields or zero cost are rejected before any
result is written.

```bash
python -m symbolic_expr.examples.query_filter
```

---

### Example 4 — Custom extension passes

Demonstrates the user-facing extension API by implementing two
custom passes (`VariableCollectorPass` and `DivisionDepthPass`).

```bash
python -m symbolic_expr.examples.custom_pass
```

---

## Using the String Parser

```python
from symbolic_expr import parse

# Build an expression from a string
expr = parse("(price - discount) / quantity")

# Validate and evaluate
result = expr.evaluate({"price": 100, "discount": 20, "quantity": 4})
print(result)   # 20.0

# Bad input: meaningful error message with source pointer
parse("2 + * 3")
# ParseError: Parse error at position 4: Expected a number, variable, or '('
#   2 + * 3
#       ^
```

---

## Using the Framework Programmatically

```python
from symbolic_expr import Var, sqrt, log, parse, ExprPass

# --- Build expressions ---
x = Var("x")
y = Var("y")
expr = (x + y) / sqrt(x)

# --- Single-environment evaluation (validates first) ---
result = expr.evaluate({"x": 9.0, "y": 6.0})   # => 5.0

# --- Batch pre-flight (no side effects on failure) ---
rows = [
    {"x": 9.0, "y":  6.0},
    {"x": 0.0, "y":  3.0},   # sqrt(0) is fine; x=0 means (x+y)/sqrt(x) = inf — but sqrt(0)=0, so div/0
    {"x": 4.0, "y": -2.0},
]
failures = expr.validate_batch(rows)
for idx, err in failures:
    print(f"Row {idx}: {err}")

# --- Simplification ---
verbose = (x * 1) + (y - y)
print(verbose.simplify())   # => x

# --- Custom pass ---
class VarCollector(ExprPass):
    def __init__(self):
        self.names = set()
    def visit_Var(self, node):
        self.names.add(node.name)
        return node
    def visit_Const(self, node):
        return node
    def visit_BinOp(self, node):
        self.visit(node.left)
        self.visit(node.right)
        return node
    def visit_UnaryOp(self, node):
        self.visit(node.operand)
        return node

col = VarCollector()
expr.apply_pass(col)
print(col.names)   # {'x', 'y'}
```

---

## Running the Tests

### Unit tests only

```bash
pytest tests/
```

### Unit tests + property-based tests

```bash
pytest tests/ -v
```

### With coverage report

```bash
pytest tests/ --cov=symbolic_expr --cov-report=term-missing
```

The test suite is split into four files:

| File | What it tests |
|------|--------------|
| `tests/test_core.py` | Node construction, operator overloading, `evaluate()` |
| `tests/test_validation.py` | `ValidationPass`, `validate_batch`, `evaluate_batch` |
| `tests/test_simplification.py` | `SimplificationPass` identity rules and constant folding |
| `tests/test_parser.py` | String parser, combinator library primitives, error messages |
| `tests/test_property.py` | Hypothesis property-based tests (algebraic laws) |

---

## Project Structure

```
symbolic_expr/
├── __init__.py            public API
├── core/
│   ├── errors.py          exception hierarchy
│   ├── expr.py            Expr base class + high-level API
│   └── nodes.py           Var, Const, BinOp, UnaryOp + sqrt/log/absolute
├── passes/
│   ├── base.py            ExprPass (visitor base — extend this)
│   ├── evaluation.py      EvaluationPass
│   ├── validation.py      ValidationPass
│   └── simplification.py  SimplificationPass
├── parser/
│   ├── combinator.py      parser combinator library (from scratch)
│   └── parser.py          arithmetic expression parser
└── examples/
    ├── pricing.py         Example 1: pricing formula
    ├── scientific.py      Example 2: SNR / domain errors
    ├── query_filter.py    Example 3: product scoring pipeline
    └── custom_pass.py     Example 4: custom extension API
tests/
├── test_core.py
├── test_validation.py
├── test_simplification.py
├── test_parser.py
└── test_property.py       Hypothesis property-based tests
```
