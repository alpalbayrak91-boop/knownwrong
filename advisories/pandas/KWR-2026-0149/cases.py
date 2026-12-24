"""pandas Rolling/Expanding skew and kurt return NaN for low-variance windows.

The rolling moment computation checks m2 <= nobs * 1e-14 (population variance
<= 1e-14) and returns NaN, although skewness and kurtosis are invariant under
positive rescaling and translation.
"""


def cases():
    low = [1.0e-8, 2.0e-8, 1.5e-8, 3.0e-8, 2.5e-8, 1.2e-8, 2.8e-8, 1.9e-8]
    low2 = [-2.0e-8, -1.0e-8, -1.5e-8, -3.0e-8, -2.5e-8, -1.2e-8, -2.8e-8, -1.9e-8]
    normal = [x * 1.0e8 for x in low]
    normal2 = [x * 1.0e8 for x in low2]
    return [
        ("rolling skew, values ~1e-8", True,
         {"values": low, "kind": "rolling", "window": 5, "min_periods": 5, "method": "skew", "dtype": "float64", "container": "Series"}),
        ("rolling kurt, values ~1e-8", True,
         {"values": low, "kind": "rolling", "window": 5, "min_periods": 5, "method": "kurt", "dtype": "float64", "container": "Series"}),
        ("expanding skew, negative values ~1e-8", True,
         {"values": low2, "kind": "expanding", "window": None, "min_periods": 3, "method": "skew", "dtype": "float64", "container": "Series"}),
        ("expanding kurt, DataFrame values ~1e-8", True,
         {"values": low2, "kind": "expanding", "window": None, "min_periods": 4, "method": "kurt", "dtype": "float64", "container": "DataFrame"}),
        ("rolling skew, same values rescaled to ~1", False,
         {"values": normal, "kind": "rolling", "window": 5, "min_periods": 5, "method": "skew", "dtype": "float64", "container": "Series"}),
        ("rolling kurt, same values rescaled to ~1", False,
         {"values": normal, "kind": "rolling", "window": 5, "min_periods": 5, "method": "kurt", "dtype": "float64", "container": "Series"}),
        ("expanding skew, negative values rescaled to ~1", False,
         {"values": normal2, "kind": "expanding", "window": None, "min_periods": 3, "method": "skew", "dtype": "float64", "container": "Series"}),
        ("rolling kurt, pop_var just above 1e-14", False,
         {"values": [0.0, 1.44e-7, 0.72e-7, 2.88e-7, 2.16e-7], "kind": "rolling", "window": 5, "min_periods": 5, "method": "kurt", "dtype": "float64", "container": "Series"}),
    ]


def _win_obj(p):
    import pandas as pd

    obj = pd.DataFrame({"a": p["values"]}, dtype=p["dtype"]) if p["container"] == "DataFrame" else pd.Series(p["values"], dtype=p["dtype"])
    if p["kind"] == "expanding":
        return obj.expanding(min_periods=p["min_periods"])
    return obj.rolling(window=p["window"], min_periods=p["min_periods"])


def observed(p):
    res = getattr(_win_obj(p), p["method"])()
    if p["container"] == "DataFrame":
        res = res["a"]
    return [float(value) for value in res.tolist()]


def expected(p):
    # Unbiased Fisher-Pearson sample skewness and bias-corrected Fisher excess kurtosis.
    # For constant windows (all non-missing values equal), both are undefined (NaN).
    import math

    values = p["values"]
    w = p["window"]
    mp = p["min_periods"]
    min_req = 3 if p["method"] == "skew" else 4
    out = []
    for i in range(len(values)):
        start = 0 if p["kind"] == "expanding" else max(0, i + 1 - w)
        win = [x for x in values[start:i + 1] if x is not None]
        n = len(win)
        if n < mp or n < min_req or min(win) == max(win):
            out.append(float("nan"))
            continue

        mean = math.fsum(win) / n
        deviations = [x - mean for x in win]
        m2 = math.fsum(d * d for d in deviations) / n
        m3 = math.fsum(d ** 3 for d in deviations) / n
        m4 = math.fsum(d ** 4 for d in deviations) / n

        if p["method"] == "skew":
            g1 = m3 / (m2 ** 1.5)
            out.append(math.sqrt(n * (n - 1)) / (n - 2) * g1)
        else:
            g2 = m4 / (m2 ** 2) - 3.0
            out.append((n - 1) / ((n - 2) * (n - 3)) * ((n + 1) * g2 + 6.0))
    return out


def same(a, b):
    if len(a) != len(b):
        return False
    for x, y in zip(a, b):
        if x != x and y != y:  # both NaN
            continue
        if x != x or y != y:
            return False
        # The absolute component accommodates roundoff in skewness values whose
        # mathematically correct result is zero; float32 inputs also lose ~1e-6 precision.
        if abs(x - y) > 1e-5 * max(1.0, abs(x), abs(y)):
            return False
    return True
