"""polars horizontal min/max mishandle NaN in multi-row frames."""
import math


def cases():
    nan = float("nan")
    return [
        ("min, four columns, true minimum before NaN", True,
         {"op": "min", "args": ["a", "b", "c", "d"],
          "cols": {"a": [1.0, 9.0], "b": [nan, 9.0],
                   "c": [2.0, 9.0], "d": [3.0, 9.0]}}),
        ("max, four columns, true maximum before NaN", True,
         {"op": "max", "args": ["a", "b", "c", "d"],
          "cols": {"a": [3.0, 9.0], "b": [nan, 9.0],
                   "c": [1.0, 9.0], "d": [2.0, 9.0]}}),
        ("min, NaN column listed last", True,
         {"op": "min", "args": ["b", "c", "a"],
          "cols": {"a": [nan, 1.0], "b": [20.0, 2.0], "c": [30.0, 3.0]}}),
        ("max, NaN column versus scalar literal", True,
         {"op": "max", "args": ["a", 20.0],
          "cols": {"a": [nan, 1.0], "b": [20.0, 20.0]}}),
        ("min, same four columns without NaN", False,
         {"op": "min", "args": ["a", "b", "c", "d"],
          "cols": {"a": [1.0, 9.0], "b": [4.0, 9.0],
                   "c": [2.0, 9.0], "d": [3.0, 9.0]}}),
        ("max, same four columns without NaN", False,
         {"op": "max", "args": ["a", "b", "c", "d"],
          "cols": {"a": [3.0, 9.0], "b": [4.0, 9.0],
                   "c": [1.0, 9.0], "d": [2.0, 9.0]}}),
        ("min, NaN column listed first", False,
         {"op": "min", "args": ["a", "b", "c"],
          "cols": {"a": [nan, 1.0], "b": [20.0, 2.0], "c": [30.0, 3.0]}}),
        ("max, numeric column instead of scalar literal", False,
         {"op": "max", "args": ["a", "b"],
          "cols": {"a": [nan, 1.0], "b": [20.0, 20.0]}}),
    ]


def observed(p):
    import polars as pl
    inputs = [arg if isinstance(arg, str) else pl.lit(arg) for arg in p["args"]]
    expr = getattr(pl, p["op"] + "_horizontal")(*inputs)
    return float(pl.DataFrame(p["cols"]).select(expr).item(0, 0))


def expected(p):
    # The accepted fix says "Ignore nans in (min|max)_horizontal": like Series.min
    # and Series.max, take the horizontal extremum over the non-NaN values.
    values = [p["cols"][arg][0] if isinstance(arg, str) else arg
              for arg in p["args"]]
    values = [value for value in values if not math.isnan(value)]
    return min(values) if p["op"] == "min" else max(values)
