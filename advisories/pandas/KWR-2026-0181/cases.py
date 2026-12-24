"""Rolling and expanding skew and kurtosis give 0.0 / -3.0 for constant windows."""
import math


def cases():
    return [
        ("rolling skew, constant window of 5", True,
         {"values": [42.0] * 5, "kind": "rolling", "window": 5, "min_periods": 5, "stat": "skew", "dtype": "float64", "container": "Series"}),
        ("rolling kurt, constant window of 5", True,
         {"values": [42.0] * 5, "kind": "rolling", "window": 5, "min_periods": 5, "stat": "kurt", "dtype": "float64", "container": "Series"}),
        ("rolling skew, constant with NaN and min_periods=3", True,
         {"values": [7.5, None, 7.5, 7.5, 7.5], "kind": "rolling", "window": 5, "min_periods": 3, "stat": "skew", "dtype": "Float64", "container": "Series"}),
        ("expanding kurt, DataFrame constant window of 4", True,
         {"values": [-1.0] * 4, "kind": "expanding", "window": None, "min_periods": 4, "stat": "kurt", "dtype": "float64", "container": "DataFrame"}),
        ("rolling skew, one value differs", False,
         {"values": [42.0, 42.0, 42.0, 42.0, 43.0], "kind": "rolling", "window": 5, "min_periods": 5, "stat": "skew", "dtype": "float64", "container": "Series"}),
        ("rolling kurt, one value differs", False,
         {"values": [42.0, 42.0, 42.0, 42.0, 43.0], "kind": "rolling", "window": 5, "min_periods": 5, "stat": "kurt", "dtype": "float64", "container": "Series"}),
        ("expanding skew, nonconstant window of 4", False,
         {"values": [1.0, 2.0, 4.0, 8.0], "kind": "expanding", "window": None, "min_periods": 3, "stat": "skew", "dtype": "float64", "container": "Series"}),
        ("rolling kurt, nonconstant window of 4", False,
         {"values": [1.0, 2.0, 3.0, 4.0], "kind": "rolling", "window": 4, "min_periods": 4, "stat": "kurt", "dtype": "float64", "container": "DataFrame"}),
    ]


def _win_obj(p):
    import pandas as pd

    obj = pd.DataFrame({"a": p["values"]}, dtype=p["dtype"]) if p["container"] == "DataFrame" else pd.Series(p["values"], dtype=p["dtype"])
    if p["kind"] == "expanding":
        return obj.expanding(min_periods=p["min_periods"])
    return obj.rolling(p["window"], min_periods=p["min_periods"])


def observed(p):
    res = getattr(_win_obj(p), p["stat"])()
    if p["container"] == "DataFrame":
        res = res["a"]
    return [None if v != v else float(v) for v in res.tolist()]


def expected(p):
    # Unbiased Fisher-Pearson sample skewness and bias-corrected Fisher excess kurtosis.
    # If all non-missing values in a window are equal, s is zero and these standardized
    # moments are undefined, so NaN (represented as None) is the correct result.
    values = p["values"]
    w = p["window"]
    mp = p["min_periods"]
    min_req = 3 if p["stat"] == "skew" else 4
    out = []
    for i in range(len(values)):
        start = 0 if p["kind"] == "expanding" else max(0, i + 1 - w)
        xs = [x for x in values[start:i + 1] if x is not None]
        n = len(xs)
        if n < mp or n < min_req or min(xs) == max(xs):
            out.append(None)
            continue

        mean = math.fsum(xs) / n
        deviations = [x - mean for x in xs]
        s = math.sqrt(math.fsum(d * d for d in deviations) / (n - 1))
        z = [d / s for d in deviations]

        if p["stat"] == "skew":
            out.append(n * math.fsum(v ** 3 for v in z) / ((n - 1) * (n - 2)))
        else:
            out.append(
                n * (n + 1) * math.fsum(v ** 4 for v in z)
                / ((n - 1) * (n - 2) * (n - 3))
                - 3 * (n - 1) ** 2 / ((n - 2) * (n - 3))
            )
    return out


def same(a, b):
    # Old releases compute kurtosis with a numerically unstable one-pass formula,
    # and float32 inputs also lose precision, so finite values allow 1e-5 relative error.
    # NaN (None) must match exactly.
    if len(a) != len(b):
        return False
    for x, y in zip(a, b):
        if x is None or y is None:
            if x is not y:
                return False
        elif abs(x - y) > 1e-5 * max(1.0, abs(y)):
            return False
    return True
