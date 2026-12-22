"""pandas Series.kurt() reports 0 instead of NaN for constant data.

pandas' nanops.nankurt guards against floating point summation error by returning
0.0 when the computed variance is (numerically) zero.  scipy.stats.kurtosis, and
the fixed pandas 3.1 implementation, return NaN for such degenerate input.
"""


def cases():
    return [
        ("constant series", True, {"values": [5.0, 5.0, 5.0, 5.0, 5.0]}),
        ("constant series, negative", True, {"values": [-2.5, -2.5, -2.5, -2.5]}),
        ("constant series, zeros", True, {"values": [0.0, 0.0, 0.0, 0.0, 0.0, 0.0]}),
        ("constant series, large value", True, {"values": [1e6, 1e6, 1e6, 1e6]}),
        ("ordinary spread", False, {"values": [1.0, 2.0, 3.0, 4.0, 10.0]}),
        ("two distinct values", False, {"values": [0.0, 0.0, 1.0, 1.0, 1.0]}),
        ("symmetric spread", False, {"values": [-1.0, 0.0, 1.0, 0.0, -1.0, 2.0]}),
    ]


def observed(p):
    import pandas as pd
    return float(pd.Series(p["values"]).kurt())


def expected(p):
    # The bias-corrected Fisher kurtosis is only defined when the sample variance
    # is non-zero.  For a constant sample the variance is exactly 0, so the
    # statistic is undefined and scipy.stats.kurtosis / pandas 3.1 return NaN.
    xs = [float(v) for v in p["values"]]
    n = len(xs)
    mean = sum(xs) / n
    m2 = sum((x - mean) ** 2 for x in xs) / n
    if m2 == 0.0:
        return float("nan")
    # Otherwise the standard bias-corrected Fisher kurtosis:
    # g2 = m4/m2**2 - 3, then G2 = ((n+1)*g2 + 6) * (n-1) / ((n-2)*(n-3))
    m4 = sum((x - mean) ** 4 for x in xs) / n
    g2 = m4 / (m2 * m2) - 3.0
    return ((n + 1) * g2 + 6.0) * (n - 1) / ((n - 2) * (n - 3))


def same(a, b):
    if a != a and b != b:  # both NaN
        return True
    if a != a or b != b:
        return False
    return abs(a - b) <= 1e-9 * max(1.0, abs(a), abs(b))
