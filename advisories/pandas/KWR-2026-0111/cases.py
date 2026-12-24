"""pandas.Timedelta.total_seconds() drops the nanosecond component whenever it is nonzero (GH#46819)."""
import math


def cases():
    return [
        ("500 ns", True, {"ns": 500}),
        ("1 ns", True, {"ns": 1}),
        ("999 ns", True, {"ns": 999}),
        ("1 us + 500 ns", True, {"ns": 1500}),
        ("1 ms + 2 us + 3 ns", True, {"ns": 1_002_003}),
        ("1 s + 500 ns", True, {"ns": 1_000_000_500}),
        ("negative 1 ns", True, {"ns": -1}),
        ("negative 1 us + 500 ns", True, {"ns": -1500}),
        # Near misses
        ("1 microsecond", False, {"ns": 1000}),
        ("100 microseconds", False, {"ns": 100_000}),
        ("negative 1 microsecond", False, {"ns": -1000}),
        ("1 second", False, {"ns": 1_000_000_000}),
        ("zero", False, {"ns": 0}),
    ]


def observed(p):
    import pandas as pd

    return float(pd.Timedelta(p["ns"], unit="ns").total_seconds())


def expected(p):
    # Split into integer floor seconds and non-negative sub-second residual,
    # matching IEEE-754 float64 division and avoiding cancellation errors.
    floor_s, residual = divmod(p["ns"], 1_000_000_000)
    if residual == 0:
        return float(floor_s)
    return float(floor_s + residual / 1_000_000_000)


def same(a, b):
    return math.isclose(a, b, rel_tol=1e-15, abs_tol=1e-300)
