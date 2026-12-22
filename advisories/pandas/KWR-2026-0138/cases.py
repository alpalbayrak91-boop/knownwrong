"""pandas rolling std loses small values' variance just after a huge value leaves the window."""
import math


def cases():
    return [
        ("issue sample, window 5 min 3", True,
         {"values": [9.54e8, 0.6225, None, 0.0, 1.14, 0.0],
          "window": 5, "min_periods": 3}),
        ("large then small, window 3", True,
         {"values": [1.0e8, 1.0, 2.0, 3.0],
          "window": 3, "min_periods": 3}),
        ("large then small, window 4", True,
         {"values": [5.0e8, 0.5, 1.5, 2.5, 3.5],
          "window": 4, "min_periods": 4}),
        ("all small values", False,
         {"values": [1.0, 2.0, 3.0, 4.0, 5.0],
          "window": 3, "min_periods": 3}),
        ("window 4, large value never leaves a reported window", False,
         {"values": [1.0e8, 1.0, 2.0, 3.0],
          "window": 4, "min_periods": 4}),
        ("window 3, no reported window after the large value leaves", False,
         {"values": [1.0e8, 1.0, 2.0],
          "window": 3, "min_periods": 3}),
    ]


def observed(p):
    import pandas as pd
    s = pd.Series(p["values"], dtype="float64")
    out = s.rolling(p["window"], p["min_periods"]).std()
    return [None if v != v else float(v) for v in out.tolist()]


def expected(p):
    # pandas documents std's divisor as "N - ddof", and rolling.std defaults
    # to ddof=1. Compute that sample standard deviation directly from the
    # non-missing values inside each fixed window, using two passes so the
    # running-update cancellation cannot affect the reference value.
    values, w, mp = p["values"], p["window"], p["min_periods"]
    out = []
    for i in range(len(values)):
        win = [v for v in values[max(0, i - w + 1):i + 1] if v is not None]
        if len(win) < mp:
            out.append(None)
        else:
            mean = sum(win) / len(win)
            var = sum((v - mean) ** 2 for v in win) / (len(win) - 1)
            out.append(math.sqrt(var))
    return out


def same(a, b):
    if len(a) != len(b):
        return False
    for x, y in zip(a, b):
        if x is None or y is None:
            if x is not y:
                return False
        elif not math.isclose(x, y, rel_tol=1e-9, abs_tol=1e-12):
            return False
    return True
