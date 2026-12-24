"""polars rolling_quantile(interpolation='nearest') can select the wrong order statistic."""

import math


def cases():
    return [
        (
            "default nearest n=10, q=0.9: index 8 vs 9",
            True,
            {"values": list(range(10)), "q": 0.9, "window": 10, "min_samples": 10, "interpolation": None},
        ),
        (
            "n=5, q=0.6: index 2 vs 3",
            True,
            {"values": [50, 10, 40, 20, 30], "q": 0.6, "window": 5, "min_samples": 5, "interpolation": "nearest"},
        ),
        (
            "with null, m=5, q=0.6",
            True,
            {"values": [None, 50, 10, 40, 20, 30], "q": 0.6, "window": 6, "min_samples": 5, "interpolation": "nearest"},
        ),
        (
            "partial window ms=5 w=10 q=0.6",
            True,
            {"values": list(range(10)), "q": 0.6, "window": 10, "min_samples": 5, "interpolation": "nearest"},
        ),
        (
            "n=7, q=0.2: both index calculations give 1",
            False,
            {"values": [7, 1, 6, 2, 5, 3, 4], "q": 0.2, "window": 7, "min_samples": 7, "interpolation": "nearest"},
        ),
        (
            "half-way tie n=4, q=0.5",
            False,
            {"values": [10, 20, 30, 40], "q": 0.5, "window": 4, "min_samples": 4, "interpolation": "nearest"},
        ),
        (
            "linear interpolation",
            False,
            {"values": list(range(10)), "q": 0.9, "window": 10, "min_samples": 10, "interpolation": "linear"},
        ),
    ]


def observed(p):
    import polars as pl

    s = pl.Series("v", p["values"], dtype=pl.Float64)
    kwargs = {"window_size": p["window"], "min_samples": p["min_samples"]}
    if p["interpolation"] is not None:
        kwargs["interpolation"] = p["interpolation"]
    out = s.rolling_quantile(p["q"], **kwargs)
    return [None if v is None else float(v) for v in out.to_list()]


def expected(p):
    vals = p["values"]
    w = p["window"]
    ms = p["min_samples"]
    q = p["q"]
    interp = p["interpolation"] or "nearest"
    out = []
    for i in range(len(vals)):
        win = sorted(v for v in vals[max(0, i - w + 1): i + 1] if v is not None)
        m = len(win)
        if m < ms:
            out.append(None)
            continue
        pos = q * (m - 1)
        if interp == "nearest":
            idx = min(int(math.floor(pos + 0.5)), m - 1)
            out.append(float(win[idx]))
        elif interp == "lower":
            out.append(float(win[int(math.floor(pos))]))
        elif interp == "higher":
            out.append(float(win[int(math.ceil(pos))]))
        elif interp == "midpoint":
            lo = int(math.floor(pos))
            hi = int(math.ceil(pos))
            out.append(float((win[lo] + win[hi]) / 2.0))
        else:  # linear
            lo = int(math.floor(pos))
            hi = min(lo + 1, m - 1)
            frac = pos - lo
            out.append(float(win[lo] + frac * (win[hi] - win[lo])))
    return out
