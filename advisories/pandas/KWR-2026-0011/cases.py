"""pandas rolling std/var/sem loses precision after a large outlier leaves the window."""
import math


def cases():
    repro = [1.2e3, 1.3e17, 1.5e17, 1.995e3, 1.990e3]
    kwr0138 = [9.54e8, 0.6225, None, 0.0, 1.14, 0.0]
    return [
        ("issue repro, window 2, std", True,
         {"values": repro, "window": 2, "min_periods": 2, "method": "std", "ddof": 1, "dtype": "float64", "container": "Series"}),
        ("issue repro, window 2, var", True,
         {"values": repro, "window": 2, "min_periods": 2, "method": "var", "ddof": 1, "dtype": "float64", "container": "Series"}),
        ("issue repro, window 2, sem", True,
         {"values": repro, "window": 2, "min_periods": 2, "method": "sem", "ddof": 1, "dtype": "float64", "container": "Series"}),
        ("former KWR-2026-0138 repro, window 5 min 3", True,
         {"values": kwr0138, "window": 5, "min_periods": 3, "method": "std", "ddof": 1, "dtype": "float64", "container": "DataFrame"}),
        ("outlier then two close values, ddof=0 var", True,
         {"values": [1.0e17, 1000.0, 1002.0], "window": 2, "min_periods": 2, "method": "var", "ddof": 0, "dtype": "float64", "container": "Series"}),
        ("no outlier, window 2, std", False,
         {"values": [1.0, 2.0, 4.0, 7.0], "window": 2, "min_periods": 2, "method": "std", "ddof": 1, "dtype": "float64", "container": "Series"}),
        ("outlier still inside the window", False,
         {"values": [1.0e17, 1000.0, 1002.0], "window": 3, "min_periods": 3, "method": "std", "ddof": 1, "dtype": "float64", "container": "Series"}),
        ("moderate spread, window 3, var", False,
         {"values": [10.0, 12.0, 14.0, 16.0], "window": 3, "min_periods": 3, "method": "var", "ddof": 1, "dtype": "float64", "container": "DataFrame"}),
    ]


def observed(p):
    import pandas as pd

    obj = pd.DataFrame({"a": p["values"]}, dtype=p["dtype"]) if p["container"] == "DataFrame" else pd.Series(p["values"], dtype=p["dtype"])
    r = obj.rolling(p["window"], min_periods=p["min_periods"])
    out = getattr(r, p["method"])(ddof=p["ddof"])
    if p["container"] == "DataFrame":
        out = out["a"]
    return [None if v != v else float(v) for v in out.tolist()]


def expected(p):
    # Two-pass mean-centered sample variance/std/sem computed independently per window.
    vals, w, mp, method, ddof = p["values"], p["window"], p["min_periods"], p["method"], p["ddof"]
    out = []
    for i in range(len(vals)):
        win = [x for x in vals[max(0, i + 1 - w):i + 1] if x is not None]
        n = len(win)
        if n < mp or n <= ddof:
            out.append(None)
            continue
        mean = math.fsum(win) / n
        ss = math.fsum((x - mean) ** 2 for x in win)
        var = ss / (n - ddof)
        if method == "var":
            out.append(var)
        elif method == "std":
            out.append(math.sqrt(var))
        else:
            out.append(math.sqrt(var) / math.sqrt(n))
    return out


def same(a, b):
    # A tight relative tolerance avoids flagging normal float64 rounding in non-outlier
    # windows while still catching any real cancellation error from a departed outlier.
    # PR #63048 removed the consecutive-same-value zeroing shortcut, so constant windows
    # following moderate variation can retain ~1e-10 residual variance in pandas 3.0.0.
    if len(a) != len(b):
        return False
    for x, y in zip(a, b):
        if x is None or y is None:
            if x is not y:
                return False
        elif not math.isclose(x, y, rel_tol=1e-6, abs_tol=1e-10):
            return False
    return True
