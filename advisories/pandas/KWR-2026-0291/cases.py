"""Rolling min/max discards values that a later custom window includes again."""
from functools import wraps
import math


def cases():
    return [
        # Starts are 0, 0, 0, 3, 1: the last window needs indices 1 and 2 again.
        ("max, start bound falls from 3 to 1", True,
         {"values": [0.0, 10.0, -10.0, 1.0, 2.0],
          "window": [1, 2, 3, 1, 4], "op": "max", "container": "series", "dtype": "float64", "min_periods": 1}),
        ("min, start bound falls from 3 to 1", True,
         {"values": [0.0, 10.0, -10.0, 1.0, 2.0],
          "window": [1, 2, 3, 1, 4], "op": "min", "container": "series", "dtype": "float64", "min_periods": 1}),
        # Starts are 0, 0, 2, 1: index 1 is wrongly left out of the last window.
        ("max, DataFrame, int64, start bound falls from 2 to 1", True,
         {"values": [1, 5, 2, 3],
          "window": [3, 3, 1, 3], "op": "max", "container": "df", "dtype": "int64", "min_periods": 1}),
        ("min, start bound falls from 2 to 1", True,
         {"values": [5.0, 1.0, 4.0, 3.0],
          "window": [3, 3, 1, 3], "op": "min", "container": "series", "dtype": "float64", "min_periods": 1}),
        # Near miss: starts are 0, 0, 0, 2, 4, so they never decrease.
        ("max, shrinking windows with ordered starts", False,
         {"values": [0.0, 10.0, -10.0, 1.0, 2.0],
          "window": [1, 2, 3, 2, 1], "op": "max", "container": "series", "dtype": "float64", "min_periods": 1}),
        ("min, shrinking windows with ordered starts", False,
         {"values": [0.0, 10.0, -10.0, 1.0, 2.0],
          "window": [1, 2, 3, 2, 1], "op": "min", "container": "series", "dtype": "float64", "min_periods": 1}),
        # Near miss: constant windows have starts 0, 0, 1, 2, 3.
        ("max, constant custom window", False,
         {"values": [0.0, 10.0, -10.0, 1.0, 2.0],
          "window": [3, 3, 3, 3, 3], "op": "max", "container": "series", "dtype": "float64", "min_periods": 1}),
        ("min, constant custom window", False,
         {"values": [0.0, 10.0, -10.0, 1.0, 2.0],
          "window": [3, 3, 3, 3, 3], "op": "min", "container": "series", "dtype": "float64", "min_periods": 1}),
    ]


def observed(p):
    import numpy as np
    import pandas as pd
    from pandas.api.indexers import BaseIndexer

    window = np.asarray(p["window"], dtype="int64")

    class MultiWindowIndexer(BaseIndexer):
        # Pandas validates this override against the installed base method's
        # signature. wraps advertises that signature, while the step default
        # accepts both the older four-argument and newer five-argument calls.
        @wraps(BaseIndexer.get_window_bounds)
        def get_window_bounds(
            self, num_values, min_periods, center, closed, step=None
        ):
            end = np.arange(1, num_values + 1, dtype="int64")
            start = np.clip(end - window, 0, num_values)
            return start, end

    dtype = p.get("dtype", "float64")
    container = p.get("container", "series")
    if container == "df":
        obj = pd.DataFrame({"x": p["values"]}, dtype=dtype)
    else:
        obj = pd.Series(p["values"], dtype=dtype)
    rolling = obj.rolling(MultiWindowIndexer(), min_periods=p.get("min_periods", 1))
    if p["op"] == "max":
        result = rolling.max(engine="cython")
    else:
        result = rolling.min(engine="cython")
    if container == "df":
        result = result["x"]
    return [None if (x != x) else float(x) for x in result.tolist()]


def expected(p):
    # BaseIndexer.get_window_bounds documents "start indices (inclusive)" and
    # "end indices (exclusive)", so row i aggregates values[start[i]:end[i]].
    values = p["values"]
    minp = p.get("min_periods", 1)
    out = []
    for i, size in enumerate(p["window"]):
        end = i + 1
        start = max(end - size, 0)
        chunk = [v for v in values[start:end] if v is not None]
        if len(chunk) < minp:
            out.append(None)
        else:
            out.append(float(max(chunk) if p["op"] == "max" else min(chunk)))
    return out


def same(a, b):
    # Allow 1e-6 relative tolerance so non-integer float32 values match the float64 reference.
    if len(a) != len(b):
        return False
    for x, y in zip(a, b):
        if x is None or y is None:
            if x is not y:
                return False
        elif not math.isclose(x, y, rel_tol=1e-6, abs_tol=1e-6):
            return False
    return True
