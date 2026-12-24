"""pandas Rolling.sem, Expanding.sem, and their groupby forms ignore ddof in std() and divide by sqrt(count - ddof)."""
import math


def cases():
    return [
        ("rolling(2).sem() default ddof=1", True,
         {"values": [0.0, 1.0], "window": 2, "ddof": 1, "kind": "rolling", "container": "series", "min_periods": None, "dtype": "float64"}),
        ("rolling(3).sem(ddof=0) on DataFrame", True,
         {"values": [1.0, 2.0, 4.0], "window": 3, "ddof": 0, "kind": "rolling", "container": "df", "min_periods": None, "dtype": "float64"}),
        ("expanding().sem(ddof=1)", True,
         {"values": [1.0, 2.0, 4.0, 8.0], "window": 4, "ddof": 1, "kind": "expanding", "container": "series", "min_periods": 1, "dtype": "float64"}),
        ("groupby expanding().sem(ddof=0)", True,
         {"values": [1.0, 2.0, 4.0], "window": 3, "ddof": 0, "kind": "groupby_expanding", "container": "df", "min_periods": 1, "dtype": "float64"}),
        ("window 2, constant values, ddof=1", False,
         {"values": [7.0, 7.0, 7.0], "window": 2, "ddof": 1, "kind": "rolling", "container": "series", "min_periods": None, "dtype": "float64"}),
        ("window 3, constant values, ddof=0", False,
         {"values": [5.0, 5.0, 5.0, 5.0], "window": 3, "ddof": 0, "kind": "rolling", "container": "series", "min_periods": None, "dtype": "float64"}),
        ("window 1, ddof=1", False,
         {"values": [1.0, 2.0, 3.0], "window": 1, "ddof": 1, "kind": "rolling", "container": "series", "min_periods": 1, "dtype": "float64"}),
    ]


def _win_obj(p):
    import pandas as pd
    dtype = p.get("dtype", "float64")
    kind = p.get("kind", "rolling")
    container = p.get("container", "series")
    minp = p.get("min_periods")
    vals = p["values"]
    if kind in ("groupby_rolling", "groupby_expanding"):
        df = pd.DataFrame({"g": ["a"] * len(vals), "x": pd.Series(vals, dtype=dtype)})
        gb = df.groupby("g")
        if kind == "groupby_rolling":
            return gb.rolling(p["window"], min_periods=minp), "df"
        return gb.expanding(min_periods=1 if minp is None else minp), "df"
    if container == "df":
        obj = pd.DataFrame({"x": pd.Series(vals, dtype=dtype)})
    else:
        obj = pd.Series(vals, dtype=dtype)
    if kind == "expanding":
        return obj.expanding(min_periods=1 if minp is None else minp), container
    return obj.rolling(p["window"], min_periods=minp), container


def observed(p):
    w, container = _win_obj(p)
    r = w.sem(ddof=p.get("ddof", 1))
    if container == "df":
        r = r["x"]
    val = r.iloc[-1]
    return None if (val != val) else float(val)


def expected(p):
    # Standard error of the mean: std(ddof) / sqrt(count).
    # Only the last window is compared (same as original cases.py).
    kind = p.get("kind", "rolling")
    ddof = p.get("ddof", 1)
    vals = p["values"]
    if kind in ("expanding", "groupby_expanding"):
        window_slice = vals
        minp = 1 if p.get("min_periods") is None else p["min_periods"]
    else:
        w = p["window"]
        window_slice = vals[-w:]
        minp = w if p.get("min_periods") is None else p["min_periods"]
    clean = [float(x) for x in window_slice if x is not None]
    n = len(clean)
    if n < minp or n <= ddof or n == 0:
        return None
    mean = sum(clean) / n
    var = sum((x - mean) ** 2 for x in clean) / (n - ddof)
    return math.sqrt(var) / math.sqrt(n)


def same(a, b):
    # Allow 1e-6 relative tolerance so non-integer float32 inputs match the float64 reference.
    if a is None or b is None:
        return a is b
    return math.isclose(a, b, rel_tol=1e-6, abs_tol=1e-6)
