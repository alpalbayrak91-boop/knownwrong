"""Rolling skew and kurtosis give finite values for degenerate constant windows."""
import math


def cases():
    return [
        ("skew, constant window of 5", True,
         {"values": [42] * 5, "window": 5, "stat": "skew"}),
        ("kurt, constant window of 5", True,
         {"values": [42] * 5, "window": 5, "stat": "kurt"}),
        ("skew, constant window of 3", True,
         {"values": [7.5] * 3, "window": 3, "stat": "skew"}),
        ("kurt, constant window of 4", True,
         {"values": [-1.0] * 4, "window": 4, "stat": "kurt"}),
        ("skew, one value differs", False,
         {"values": [42, 42, 42, 42, 43], "window": 5, "stat": "skew"}),
        ("kurt, one value differs", False,
         {"values": [42, 42, 42, 42, 43], "window": 5, "stat": "kurt"}),
        ("skew, nonconstant window of 4", False,
         {"values": [1, 2, 4, 8], "window": 4, "stat": "skew"}),
        ("kurt, nonconstant window of 4", False,
         {"values": [1, 2, 3, 4], "window": 4, "stat": "kurt"}),
    ]


def observed(p):
    import pandas as pd

    rolling = pd.Series(p["values"], dtype="float64").rolling(p["window"])
    value = getattr(rolling, p["stat"])().iloc[-1]
    return None if value != value else float(value)


def expected(p):
    # pandas documents "unbiased" skew and "Fisher's definition of kurtosis".
    # With s the sample standard deviation, their bias-corrected formulas are:
    # skew = n/((n-1)(n-2)) * sum(((x-mean)/s)**3)
    # kurt = n(n+1)/((n-1)(n-2)(n-3)) * sum(((x-mean)/s)**4)
    #        - 3(n-1)**2/((n-2)(n-3)).
    # If all values are equal, s is zero and these standardized moments are
    # undefined; NaN is therefore the correct result (represented by None).
    w = p["window"]
    xs = p["values"][-w:]
    n = len(xs)
    if min(xs) == max(xs):
        return None

    mean = math.fsum(xs) / n
    deviations = [x - mean for x in xs]
    s = math.sqrt(math.fsum(d * d for d in deviations) / (n - 1))
    z = [d / s for d in deviations]

    if p["stat"] == "skew":
        return n * math.fsum(v ** 3 for v in z) / ((n - 1) * (n - 2))

    return (
        n * (n + 1) * math.fsum(v ** 4 for v in z)
        / ((n - 1) * (n - 2) * (n - 3))
        - 3 * (n - 1) ** 2 / ((n - 2) * (n - 3))
    )


def same(a, b):
    # Old releases compute kurtosis with a numerically unstable one-pass formula,
    # so non-degenerate near misses can differ from the exact value by ~1e-7.
    # NaN (None) must match exactly; finite values are compared loosely.
    if a is None or b is None:
        return a is None and b is None
    return abs(a - b) <= 1e-5 * max(1.0, abs(b))
