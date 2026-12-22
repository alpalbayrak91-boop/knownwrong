"""pandas Rolling.count() with min_periods=None mutates the Rolling object's min_periods to 0,
so a later .sum() on the same object no longer requires a full window (pandas 1.2.0-1.2.1)."""


def cases():
    return [
        ("count then sum, min_periods=None", True,
         {"values": [None, 1.0, 2.0], "window": 2, "min_periods": None, "call_count": True}),
        ("count then sum, leading NaN, window 3", True,
         {"values": [None, None, 5.0, 6.0], "window": 3, "min_periods": None, "call_count": True}),
        ("count then sum, trailing NaN", True,
         {"values": [1.0, 2.0, None], "window": 2, "min_periods": None, "call_count": True}),
        ("sum only, min_periods=None", False,
         {"values": [None, 1.0, 2.0], "window": 2, "min_periods": None, "call_count": False}),
        ("count then sum, explicit min_periods", False,
         {"values": [None, 1.0, 2.0], "window": 2, "min_periods": 2, "call_count": True}),
        ("count then sum, min_periods=1", False,
         {"values": [None, 1.0, 2.0], "window": 2, "min_periods": 1, "call_count": True}),
    ]


def observed(p):
    import pandas as pd
    s = pd.Series(p["values"], dtype="float64")
    r = s.rolling(window=p["window"], min_periods=p["min_periods"])
    if p["call_count"]:
        r.count()
    return [float(v) for v in r.sum().tolist()]


def expected(p):
    # Documented rule: for Rolling.sum, "min_periods: Minimum number of observations in window
    # required to have a value (otherwise result is NA). The default, None, is equivalent to
    # setting min_periods equal to the size of the window." Rolling.count must not change that.
    w = p["window"]
    mp = w if p["min_periods"] is None else p["min_periods"]
    vals = p["values"]
    out = []
    for i in range(len(vals)):
        window = vals[max(0, i - w + 1): i + 1]
        present = [v for v in window if v is not None]
        out.append(float(sum(present)) if len(present) >= mp else float("nan"))
    return out


def same(a, b):
    if len(a) != len(b):
        return False
    for x, y in zip(a, b):
        if x != x and y != y:      # both NaN
            continue
        if x != x or y != y:
            return False
        if abs(x - y) > 1e-9 * max(1.0, abs(x), abs(y)):
            return False
    return True
