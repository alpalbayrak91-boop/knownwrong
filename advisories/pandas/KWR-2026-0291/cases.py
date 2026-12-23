"""Rolling min/max discards values that a later custom window includes again."""
from functools import wraps


def cases():
    return [
        # Starts are 0, 0, 0, 3, 1: the last window needs indices 1 and 2 again.
        ("max, start bound falls from 3 to 1", True,
         {"values": [0.0, 10.0, -10.0, 1.0, 2.0],
          "window": [1, 2, 3, 1, 4], "op": "max"}),
        ("min, start bound falls from 3 to 1", True,
         {"values": [0.0, 10.0, -10.0, 1.0, 2.0],
          "window": [1, 2, 3, 1, 4], "op": "min"}),
        # Starts are 0, 0, 2, 1: index 1 is wrongly left out of the last window.
        ("max, start bound falls from 2 to 1", True,
         {"values": [1.0, 5.0, 2.0, 3.0],
          "window": [3, 3, 1, 3], "op": "max"}),
        ("min, start bound falls from 2 to 1", True,
         {"values": [5.0, 1.0, 4.0, 3.0],
          "window": [3, 3, 1, 3], "op": "min"}),
        # Near miss: starts are 0, 0, 0, 2, 4, so they never decrease.
        ("max, shrinking windows with ordered starts", False,
         {"values": [0.0, 10.0, -10.0, 1.0, 2.0],
          "window": [1, 2, 3, 2, 1], "op": "max"}),
        ("min, shrinking windows with ordered starts", False,
         {"values": [0.0, 10.0, -10.0, 1.0, 2.0],
          "window": [1, 2, 3, 2, 1], "op": "min"}),
        # Near miss: constant windows have starts 0, 0, 1, 2, 3.
        ("max, constant custom window", False,
         {"values": [0.0, 10.0, -10.0, 1.0, 2.0],
          "window": [3, 3, 3, 3, 3], "op": "max"}),
        ("min, constant custom window", False,
         {"values": [0.0, 10.0, -10.0, 1.0, 2.0],
          "window": [3, 3, 3, 3, 3], "op": "min"}),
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

    s = pd.Series(p["values"], dtype="float64")
    rolling = s.rolling(MultiWindowIndexer(), min_periods=1)
    if p["op"] == "max":
        result = rolling.max(engine="cython")
    else:
        result = rolling.min(engine="cython")
    return [float(x) for x in result.tolist()]


def expected(p):
    # BaseIndexer.get_window_bounds documents "start indices (inclusive)" and
    # "end indices (exclusive)", so row i aggregates values[start[i]:end[i]].
    values = p["values"]
    out = []
    for i, size in enumerate(p["window"]):
        end = i + 1
        start = max(end - size, 0)
        chunk = values[start:end]
        out.append(max(chunk) if p["op"] == "max" else min(chunk))
    return out
