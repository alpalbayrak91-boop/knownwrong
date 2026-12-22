"""pandas.Timedelta.total_seconds() ignores the nanosecond component (GH#46819)."""


def cases():
    return [
        ("500 ns", True, {"ns": 500}),
        ("1 ns", True, {"ns": 1}),
        ("42 ns", True, {"ns": 42}),
        ("999 ns", True, {"ns": 999}),
        ("1 microsecond", False, {"ns": 1000}),
        ("100 microseconds", False, {"ns": 100000}),
        ("1 second", False, {"ns": 1000000000}),
        ("zero", False, {"ns": 0}),
    ]


def observed(p):
    import pandas as pd
    return float(pd.Timedelta(p["ns"], unit="ns").total_seconds())


def expected(p):
    # A Timedelta of n nanoseconds is exactly n * 1e-9 seconds; total_seconds()
    # is documented to return the total duration in seconds as a float.
    return p["ns"] / 1e9
