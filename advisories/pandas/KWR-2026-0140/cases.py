"""DataFrame.shift(axis=1) must shift across all columns, not independently per block."""
import math


def cases():
    return [
        ("mixed int64/float64, shift(1, axis=1)", True,
         {"cols": [[1, 2], [3.0, 4.0], [5, 6]], "dtypes": ["int64", "float64", "int64"],
          "unconsolidated": False, "periods": 1, "axis": 1, "fill_value": None}),
        ("mixed int64/float64, shift(-1, axis='columns')", True,
         {"cols": [[1, 2], [3.0, 4.0], [5, 6]], "dtypes": ["int64", "float64", "int64"],
          "unconsolidated": False, "periods": -1, "axis": "columns", "fill_value": None}),
        ("same int64 unconsolidated via concat, shift(1, axis=1)", True,
         {"cols": [[1, 2], [3, 4], [5, 6]], "dtypes": ["int64", "int64", "int64"],
          "unconsolidated": True, "periods": 1, "axis": 1, "fill_value": 0}),
        ("homogeneous consolidated int64, shift(1, axis=1)", False,
         {"cols": [[1, 2], [3, 4], [5, 6]], "dtypes": ["int64", "int64", "int64"],
          "unconsolidated": False, "periods": 1, "axis": 1, "fill_value": None}),
        ("mixed dtypes, shift(0, axis=1)", False,
         {"cols": [[1, 2], [3.0, 4.0], [5, 6]], "dtypes": ["int64", "float64", "int64"],
          "unconsolidated": False, "periods": 0, "axis": 1, "fill_value": None}),
        ("mixed dtypes, shift(1, axis=0)", False,
         {"cols": [[1, 2], [3.0, 4.0], [5, 6]], "dtypes": ["int64", "float64", "int64"],
          "unconsolidated": False, "periods": 1, "axis": 0, "fill_value": None}),
        ("mixed dtypes, abs(periods) >= ncols", False,
         {"cols": [[1, 2], [3.0, 4.0]], "dtypes": ["int64", "float64"],
          "unconsolidated": False, "periods": 2, "axis": 1, "fill_value": None}),
    ]


def _norm(v):
    if v is None or (isinstance(v, float) and math.isnan(v)):
        return None
    return float(v)


def _make_df(p, pd):
    if p["unconsolidated"]:
        parts = [
            pd.DataFrame({f"c{i}": pd.Series(col, dtype=dt)})
            for i, (col, dt) in enumerate(zip(p["cols"], p["dtypes"]))
        ]
        return pd.concat(parts, axis=1)
    return pd.DataFrame({
        f"c{i}": pd.Series(col, dtype=dt)
        for i, (col, dt) in enumerate(zip(p["cols"], p["dtypes"]))
    })


def observed(p):
    import pandas as pd

    df = _make_df(p, pd)
    kw = {"axis": p["axis"]}
    if p["fill_value"] is not None:
        kw["fill_value"] = p["fill_value"]
    res = df.shift(p["periods"], **kw)
    return [[_norm(v) for v in row] for row in res.values.tolist()]


def expected(p):
    nrows = len(p["cols"][0])
    ncols = len(p["cols"])
    rows = [[float(p["cols"][c][r]) for c in range(ncols)] for r in range(nrows)]
    fill = None if p["fill_value"] is None else float(p["fill_value"])
    k = p["periods"]
    if p["axis"] in (1, "columns"):
        out = []
        for row in rows:
            new_row = []
            for c in range(ncols):
                src = c - k
                new_row.append(row[src] if 0 <= src < ncols else fill)
            out.append(new_row)
        return out
    out = []
    for r in range(nrows):
        src = r - k
        out.append(rows[src] if 0 <= src < nrows else [fill] * ncols)
    return out
