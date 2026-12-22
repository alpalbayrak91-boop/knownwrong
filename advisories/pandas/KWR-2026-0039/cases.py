"""pandas Rolling.sem divides the rolling std by sqrt(n - 1) instead of sqrt(n)."""
import math


def cases():
    return [
        ("window 2, two points", True, {"values": [0.0, 1.0], "window": 2}),
        ("window 3, three points", True, {"values": [1.0, 2.0, 4.0], "window": 3}),
        ("window 4, five points", True, {"values": [2.0, 4.0, 4.0, 4.0, 5.0], "window": 4}),
        ("window 2, constant values", False, {"values": [7.0, 7.0, 7.0], "window": 2}),
        ("window 3, constant values", False, {"values": [5.0, 5.0, 5.0, 5.0], "window": 3}),
        ("window 4, constant values", False, {"values": [1.0, 1.0, 1.0, 1.0, 1.0], "window": 4}),
    ]


def observed(p):
    import pandas as pd
    s = pd.Series(p["values"], dtype="float64")
    return float(s.rolling(p["window"]).sem().iloc[-1])


def expected(p):
    # pandas documents Rolling.sem as "Calculate the standard error of the mean of the
    # rolling window", and Series.sem as the standard error of the mean, i.e.
    # std(ddof=1) / sqrt(count). The last window holds the final `window` values.
    # A constant window has sample std 0, so its sem is 0.
    w = p["values"][-p["window"]:]
    n = len(w)
    mean = sum(w) / n
    var = sum((x - mean) ** 2 for x in w) / (n - 1)   # sample variance, ddof=1
    return math.sqrt(var) / math.sqrt(n)
