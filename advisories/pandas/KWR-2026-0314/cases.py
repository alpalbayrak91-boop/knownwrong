"""Row-wise rolling/expanding/ewm must operate across columns regardless of numeric dtype blocks."""
import math


def cases():
    return [
        ("mixed int64 and float64, rolling(2, axis=1).sum()", True,
         {"cols": [[1, 2], [3.0, 4.0], [5, 6]], "dtypes": ["int64", "float64", "int64"],
          "op": "rolling", "window": 2, "axis": 1}),
        ("mixed int64 and int32, rolling(2, axis='columns').sum()", True,
         {"cols": [[1, 2], [3, 4], [5, 6]], "dtypes": ["int64", "int32", "int64"],
          "op": "rolling", "window": 2, "axis": "columns"}),
        ("mixed int64 and float64, expanding(axis=1).sum()", True,
         {"cols": [[1, 2], [3.0, 4.0], [5, 6]], "dtypes": ["int64", "float64", "int64"],
          "op": "expanding", "window": 2, "axis": 1}),
        ("mixed int64 and float64, ewm(span=2, axis=1).mean()", True,
         {"cols": [[1, 2], [3.0, 4.0], [5, 6]], "dtypes": ["int64", "float64", "int64"],
          "op": "ewm", "window": 2, "axis": 1}),
        ("homogeneous int64, rolling(2, axis=1).sum()", False,
         {"cols": [[1, 2], [3, 4], [5, 6]], "dtypes": ["int64", "int64", "int64"],
          "op": "rolling", "window": 2, "axis": 1}),
        ("mixed int64 and float64, rolling(1, axis=1).sum()", False,
         {"cols": [[1, 2], [3.0, 4.0], [5, 6]], "dtypes": ["int64", "float64", "int64"],
          "op": "rolling", "window": 1, "axis": 1}),
        ("mixed int64 and float64, rolling(2, axis=0).sum()", False,
         {"cols": [[1, 2], [3.0, 4.0], [5, 6]], "dtypes": ["int64", "float64", "int64"],
          "op": "rolling", "window": 2, "axis": 0}),
    ]


def _norm(v):
    if v is None or (isinstance(v, float) and math.isnan(v)):
        return None
    return round(float(v), 6)


def observed(p):
    import pandas as pd

    df = pd.DataFrame({
        f"c{i}": pd.Series(col, dtype=dt)
        for i, (col, dt) in enumerate(zip(p["cols"], p["dtypes"]))
    })
    op = p["op"]
    if op == "rolling":
        res = df.rolling(p["window"], axis=p["axis"]).sum()
    elif op == "expanding":
        res = df.expanding(axis=p["axis"]).sum()
    else:
        res = df.ewm(span=2, axis=p["axis"]).mean()
    return [[_norm(v) for v in row] for row in res.values.tolist()]


def _ewm_mean(seq, span=2):
    alpha = 2.0 / (span + 1.0)
    out = []
    num = 0.0
    den = 0.0
    for x in seq:
        num = (1.0 - alpha) * num + x
        den = (1.0 - alpha) * den + 1.0
        out.append(round(num / den, 6))
    return out


def _apply_1d(seq, op, w):
    n = len(seq)
    if op == "rolling":
        return [None if i + 1 < w else round(float(sum(seq[i - w + 1 : i + 1])), 6) for i in range(n)]
    if op == "expanding":
        return [round(float(sum(seq[: i + 1])), 6) for i in range(n)]
    return _ewm_mean(seq, span=2)


def expected(p):
    nrows = len(p["cols"][0])
    ncols = len(p["cols"])
    rows = [[float(p["cols"][c][r]) for c in range(ncols)] for r in range(nrows)]
    if p["axis"] in (1, "columns"):
        return [_apply_1d(row, p["op"], p["window"]) for row in rows]
    col_outs = [_apply_1d([rows[r][c] for r in range(nrows)], p["op"], p["window"]) for c in range(ncols)]
    return [[col_outs[c][r] for c in range(ncols)] for r in range(nrows)]
