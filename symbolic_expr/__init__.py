"""
Symbolic Expression Framework for Structured Computation in Python
==================================================================

Build, validate, and evaluate arithmetic expressions as explicit
Abstract Syntax Trees rather than executing them immediately.

Quick start::

    from symbolic_expr import Var, sqrt, parse

    # Build via operator overloading
    price    = Var("price")
    discount = Var("discount")
    quantity = Var("quantity")
    formula  = (price - discount) / quantity

    # Or build from a string
    formula = parse("(price - discount) / quantity")

    # Validate a whole batch before touching any database
    orders  = [
        {"price": 100.0, "discount": 20.0, "quantity": 4},
        {"price":  50.0, "discount": 10.0, "quantity": 0},  # will fail
    ]
    failures = formula.validate_batch(orders)
    if not failures:
        results = formula.evaluate_batch(orders)

    # Extend the framework with a custom pass
    from symbolic_expr import ExprPass
    class MyPass(ExprPass):
        def visit_Var(self, node, **kwargs):
            print(f"Saw variable: {node.name}")
            return node

    formula.apply_pass(MyPass())
"""

from symbolic_expr.core.nodes import (
    Var,
    Const,
    BinOp,
    UnaryOp,
    sqrt,
    log,
    absolute,
)
from symbolic_expr.core.errors import (
    SymbolicError,
    ValidationError,
    UndefinedVariableError,
    DivisionByZeroError,
    DomainError,
    ParseError,
)
from symbolic_expr.passes.base import ExprPass
from symbolic_expr.passes.evaluation import EvaluationPass
from symbolic_expr.passes.validation import ValidationPass
from symbolic_expr.passes.simplification import SimplificationPass
from symbolic_expr.parser.parser import parse

__all__ = [
    # Node types
    "Var", "Const", "BinOp", "UnaryOp",
    # Convenience constructors
    "sqrt", "log", "absolute",
    # Pass infrastructure
    "ExprPass", "EvaluationPass", "ValidationPass", "SimplificationPass",
    # String parser
    "parse",
    # Exceptions
    "SymbolicError", "ValidationError", "UndefinedVariableError",
    "DivisionByZeroError", "DomainError", "ParseError",
]
