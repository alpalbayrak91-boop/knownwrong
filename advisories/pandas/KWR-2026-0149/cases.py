"""pandas Rolling.skew / Rolling.kurt return NaN for low-variance windows.

The rolling moment computation uses an absolute variance threshold. Windows
whose values have magnitude around 1e-8 are therefore treated as degenerate,
although skewness and kurtosis are invariant under positive rescaling.
"""


def cases():
    low = [1.0e-8, 2.0e-8, 1.5e-8, 3.0e-8, 2.5e-8, 1.2e-8, 2.8e-8, 1.9e-8]
    low2 = [-2.0e-8, -1.0e-8, -1.5e-8, -3.0e-8, -2.5e-8, -1.2e-8, -2.8e-8, -1.9e-8]
    # These near misses differ only by a positive scale factor of 1e8.
    normal = [x * 1.0e8 for x in low]
    normal2 = [x * 1.0e8 for x in low2]
    return [
        ("skew, values ~1e-8", True, {"values": low, "window": 5, "method": "skew"}),
        ("kurt, values ~1e-8", True, {"values": low, "window": 5, "method": "kurt"}),
        ("skew, negative values ~1e-8", True, {"values": low2, "window": 5, "method": "skew"}),
        ("kurt, negative values ~1e-8", True, {"values": low2, "window": 5, "method": "kurt"}),
        ("skew, same values rescaled to ~1", False,
         {"values": normal, "window": 5, "method": "skew"}),
        ("kurt, same values rescaled to ~1", False,
         {"values": normal, "window": 5, "method": "kurt"}),
        ("skew, negative values rescaled to ~1", False,
         {"values": normal2, "window": 5, "method": "skew"}),
        ("kurt, negative values rescaled to ~1", False,
         {"values": normal2, "window": 5, "method": "kurt"}),
    ]


def observed(p):
    import pandas as pd

    result = getattr(pd.Series(p["values"]).rolling(window=p["window"]), p["method"])()
    return [float(value) for value in result.tolist()]


def expected(p):
    # These are the unbiased Fisher-Pearson sample statistics, equivalent to
    # scipy.stats.skew/kurtosis(..., bias=False). pandas documents kurt as
    # "Kurtosis obtained using Fisher's definition of kurtosis (kurtosis of
    # normal == 0.0). Normalized by N-1." Both statistics are unchanged when
    # every observation is multiplied by the same positive constant.
    import math

    w = p["window"]
    values = p["values"]
    out = []
    for i in range(len(values)):
        if i + 1 < w:
            out.append(float("nan"))  # the rolling window is not yet full
            continue

        win = values[i + 1 - w:i + 1]
        n = len(win)
        mean = sum(win) / n
        deviations = [x - mean for x in win]
        m2 = sum(d * d for d in deviations) / n
        m3 = sum(d ** 3 for d in deviations) / n
        m4 = sum(d ** 4 for d in deviations) / n

        if p["method"] == "skew":
            g1 = m3 / m2 ** 1.5
            out.append(math.sqrt(n * (n - 1)) / (n - 2) * g1)
        else:
            # Bias-corrected Fisher excess kurtosis; a normal sample has
            # population excess kurtosis zero before the finite-sample correction.
            g2 = m4 / m2 ** 2 - 3.0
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
        # The absolute component also accommodates roundoff in skewness values
        # whose mathematically correct result is zero.
        if abs(x - y) > 1e-9 * max(1.0, abs(x), abs(y)):
            return False
    return True
