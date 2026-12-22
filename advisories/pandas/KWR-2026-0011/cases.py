"""pandas rolling std/var loses all precision after a huge outlier leaves the window."""
import math


def cases():
    return [
        ("issue repro, window 2", True,
         {"values": [1.2e3, 1.3e17, 1.5e17, 1.995e3, 1.990e3], "window": 2, "method": "std"}),
        ("issue repro, var", True,
         {"values": [1.2e3, 1.3e17, 1.5e17, 1.995e3, 1.990e3], "window": 2, "method": "var"}),
        ("outlier then two close values, window 2", True,
         {"values": [1.0e17, 1000.0, 1002.0], "window": 2, "method": "std"}),
        ("outlier then two close values, window 2, var", True,
         {"values": [1.0e17, 1000.0, 1002.0], "window": 2, "method": "var"}),
        ("no outlier, window 2", False,
         {"values": [1.0, 2.0, 4.0, 7.0], "window": 2, "method": "std"}),
        ("outlier still inside the window", False,
         {"values": [1.0e17, 1000.0, 1002.0], "window": 3, "method": "std"}),
        ("moderate spread, window 3", False,
         {"values": [10.0, 12.0, 14.0, 16.0], "window": 3, "method": "var"}),
    ]


def observed(p):
    import pandas as pd
    s = pd.Series(p["values"], dtype="float64")
    r = s.rolling(p["window"])
    out = getattr(r, p["method"])().tolist()
    return [None if v != v else float(v) for v in out]


def expected(p):
    # Rolling std/var is defined per window as the sample standard deviation/variance
    # (ddof=1) of the values in that window; windows shorter than `window` are NaN.
    # Computed here with a two-pass mean-centred formula, which is exact enough for
    # these small inputs and independent of any running-sum cancellation.
    vals, w, method = p["values"], p["window"], p["method"]
    out = []
    for i in range(len(vals)):
        if i + 1 < w:
            out.append(None)
            continue
        win = vals[i + 1 - w:i + 1]
        mean = sum(win) / w
        ss = sum((x - mean) ** 2 for x in win)
        var = ss / (w - 1)
        out.append(var if method == "var" else math.sqrt(var))
    return out
