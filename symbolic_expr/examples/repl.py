"""
Interactive REPL for the symbolic expression framework.

Users type an expression, provide variable values, and the framework
validates then evaluates it — showing errors before any computation runs.

Run::

    python -m symbolic_expr.examples.repl
"""

from symbolic_expr.parser.parser import parse
from symbolic_expr.core.errors import ParseError, ValidationError


_HELP = """
Commands:
  <expression>   build and evaluate a formula  (e.g.  (price - discount) / quantity)
  simplify       simplify the last expression
  vars           show variables in the last expression
  help           show this message
  quit           exit

Supported operators : + - * /
Supported functions : sqrt(x)  log(x)  abs(x)
Example expressions :
  (price - discount) / quantity
  10 * log(signal / noise)
  sqrt(x * x + y * y)
"""


def _collect_variables(expr) -> set:
    """Return the set of variable names used in expr."""
    from symbolic_expr.examples.custom_pass import VariableCollectorPass
    collector = VariableCollectorPass()
    expr.apply_pass(collector)
    return collector.variables


def _ask_for_values(var_names: set) -> dict:
    """Prompt the user to enter a numeric value for each variable."""
    env = {}
    print("  Enter values for each variable (press Enter to cancel):")
    for name in sorted(var_names):
        while True:
            raw = input(f"    {name} = ").strip()
            if raw == "":
                return None          # user cancelled
            try:
                env[name] = float(raw)
                break
            except ValueError:
                print(f"    ! '{raw}' is not a number, try again.")
    return env


def run() -> None:
    """Start the interactive REPL."""
    print("=" * 55)
    print(" Symbolic Expression Framework — Interactive Mode")
    print("=" * 55)
    print(_HELP)

    last_expr = None

    while True:
        try:
            raw = input(">>> ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nBye!")
            break

        if not raw:
            continue

        if raw.lower() in {"quit", "exit", "q"}:
            print("Bye!")
            break

        if raw.lower() == "help":
            print(_HELP)
            continue

        if raw.lower() == "simplify":
            if last_expr is None:
                print("  ! No expression yet. Type one first.\n")
            else:
                simplified = last_expr.simplify()
                print(f"  original   : {last_expr}")
                print(f"  simplified : {simplified}\n")
            continue

        if raw.lower() == "vars":
            if last_expr is None:
                print("  ! No expression yet. Type one first.\n")
            else:
                names = _collect_variables(last_expr)
                print(f"  Variables : {sorted(names)}\n")
            continue

        # --- Parse the expression ---
        try:
            expr = parse(raw)
        except ParseError as err:
            print(f"  Parse error: {err}\n")
            continue

        last_expr = expr
        print(f"  AST : {expr}")

        var_names = _collect_variables(expr)

        # Constants-only expression — evaluate immediately
        if not var_names:
            result = expr.evaluate({})
            print(f"  Result : {result}\n")
            continue

        # Ask for variable values
        env = _ask_for_values(var_names)
        if env is None:
            print("  Cancelled.\n")
            continue

        # Validate first, then evaluate
        errors = expr.validate(env)
        if errors:
            print("  Validation failed — no evaluation performed:")
            for err in errors:
                print(f"    ! {err}")
            print()
        else:
            result = expr.evaluate(env)
            print(f"  Result : {result}\n")


if __name__ == "__main__":
    run()
