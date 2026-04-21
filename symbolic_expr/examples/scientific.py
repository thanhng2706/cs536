"""
Example 2 — Scientific formula: Signal-to-Noise Ratio.

Demonstrates the framework in a scientific computing domain where
domain errors (log of zero, sqrt of a negative) must be caught
before writing results to a report or downstream system.

Formula: SNR = 10 * log(signal / noise)   (result in decibels)

Run::

    python -m symbolic_expr.examples.scientific
"""

from symbolic_expr.core.nodes import Var, log


def run() -> None:
    """Execute the SNR example and print results to stdout."""
    signal = Var("signal")
    noise  = Var("noise")

    # 10 * log(signal / noise) — the int 10 is auto-wrapped in Const
    snr = 10 * log(signal / noise)

    print("=" * 55)
    print("Example 2: Signal-to-Noise Ratio")
    print(f"  formula : {snr}")
    print("=" * 55)

    measurements = [
        {"signal": 1000.0, "noise":  10.0},   # valid  => 20 dB
        {"signal":  500.0, "noise":   0.0},   # div/0
        {"signal":    0.0, "noise":  50.0},   # log(0) — domain error
        {"signal":  100.0, "noise":  25.0},   # valid  =>  6.02 dB
        {"signal":   50.0, "noise":  -5.0},   # log of negative — domain error
    ]

    print("\nPre-flight batch validation:")
    failures = snr.validate_batch(measurements)
    bad = {idx for idx, _ in failures}

    if failures:
        for idx, err in failures:
            print(f"  measurement #{idx}: {err}")
    else:
        print("  All measurements valid.")

    print("\nResults for valid measurements (dB):")
    for idx, env in enumerate(measurements):
        if idx in bad:
            continue
        result = snr.evaluate(env)
        print(
            f"  #{idx}  signal={env['signal']:>7.1f}  "
            f"noise={env['noise']:>6.1f}  SNR = {result:+.4f} dB"
        )


if __name__ == "__main__":
    run()
