"""polars horizontal min/max mishandle NaN."""
import math


def cases():
    nan = float("nan")
    return [
        ("min, four columns, true minimum before NaN", True,
         {"op": "min", "method": "pl", "dtype": "Float64", "args": ["a", "b", "c", "d"],
          "cols": {"a": [1.0, 9.0], "b": [nan, 9.0],
                   "c": [2.0, 9.0], "d": [3.0, 9.0]}}),
        ("max, single-row frame, NaN first", True,
         {"op": "max", "method": "df", "dtype": "Float64", "args": ["a", "b"],
          "cols": {"a": [nan], "b": [-5.0]}}),
        ("min, DataFrame.min_horizontal, Float32, NaN last", True,
         {"op": "min", "method": "df", "dtype": "Float32", "args": ["a", "b"],
          "cols": {"a": [20.0, 2.0], "b": [nan, 1.0]}}),
        ("min, same four columns without NaN", False,
         {"op": "min", "method": "pl", "dtype": "Float64", "args": ["a", "b", "c", "d"],
          "cols": {"a": [1.0, 9.0], "b": [4.0, 9.0],
                   "c": [2.0, 9.0], "d": [3.0, 9.0]}}),
        ("max, same four columns without NaN", False,
         {"op": "max", "method": "df", "dtype": "Float64", "args": ["a", "b", "c", "d"],
          "cols": {"a": [3.0, 9.0], "b": [4.0, 9.0],
                   "c": [1.0, 9.0], "d": [2.0, 9.0]}}),
        ("min, row with only NaN values", False,
         {"op": "min", "method": "pl", "dtype": "Float64", "args": ["a", "b"],
          "cols": {"a": [nan, 1.0], "b": [nan, 2.0]}}),
        ("max, nulls without NaN", False,
         {"op": "max", "method": "pl", "dtype": "Float32", "args": ["a", "b", "c"],
          "cols": {"a": [None, 1.0], "b": [20.0, None], "c": [30.0, 3.0]}}),
    ]


def observed(p):
    import polars as pl

    dtype = getattr(pl, p.get("dtype", "Float64"))
    df = pl.DataFrame({k: pl.Series(k, v, dtype=dtype) for k, v in p["cols"].items()})
    if p.get("method", "pl") == "df":
        s = getattr(df.select(p["args"]), p["op"] + "_horizontal")()
    else:
        expr = getattr(pl, p["op"] + "_horizontal")(*p["args"])
        s = df.select(expr).to_series()
    return [None if v is None else ("nan" if math.isnan(v) else float(v)) for v in s.to_list()]


def expected(p):
    n = len(next(iter(p["cols"].values())))
    out = []
    for i in range(n):
        row = [p["cols"][arg][i] for arg in p["args"]]
        non_null = [v for v in row if v is not None]
        if not non_null:
            out.append(None)
            continue
        finite = [v for v in non_null if not math.isnan(v)]
        if not finite:
            out.append("nan")
        else:
            out.append(float(min(finite) if p["op"] == "min" else max(finite)))
    return out
