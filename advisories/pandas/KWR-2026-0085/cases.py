"""pandas: .loc / .iloc with a 1-element False column mask overwrites a 1-column nullable DataFrame."""


def cases():
    return [
        ("Int64, loc, list mask, pd.NA", True,
         {"dtype": "Int64", "op": "loc", "rows": "all", "mask_box": "list",
          "values": [1, 2, 3], "mask": [False], "value": "NA"}),
        ("Float64, iloc, ndarray mask, scalar float", True,
         {"dtype": "Float64", "op": "iloc", "rows": "all", "mask_box": "ndarray",
          "values": [1.5, 2.5, 3.5], "mask": [False], "value": 9.5}),
        ("string, loc, partial row slice, string scalar", True,
         {"dtype": "string", "op": "loc", "rows": "slice", "mask_box": "series",
          "values": ["a", "b", "c"], "mask": [False], "value": "z"}),
        ("boolean, iloc, list mask, False scalar", True,
         {"dtype": "boolean", "op": "iloc", "rows": "all", "mask_box": "index",
          "values": [True, False, True], "mask": [False], "value": False}),
        ("int64 NumPy dtype, all-False mask", False,
         {"dtype": "int64", "op": "loc", "rows": "all", "mask_box": "ndarray",
          "values": [1, 2, 3], "mask": [False], "value": 99}),
        ("float64 NumPy dtype, all-False mask", False,
         {"dtype": "float64", "op": "iloc", "rows": "all", "mask_box": "list",
          "values": [1.0, 2.0, 3.0], "mask": [False], "value": "nan"}),
        ("Int64, 2 columns, all-False mask", False,
         {"dtype": "Int64", "op": "loc", "rows": "all", "mask_box": "list",
          "values": [1, 2, 3], "mask": [False, False], "value": "NA"}),
        ("Int64, 2 columns, partial True mask", False,
         {"dtype": "Int64", "op": "iloc", "rows": "all", "mask_box": "ndarray",
          "values": [1, 2, 3], "mask": [False, True], "value": 99}),
    ]


def _scalar(tag):
    import numpy as np
    import pandas as pd

    if tag == "NA":
        return pd.NA
    if tag == "nan":
        return np.nan
    return tag


def observed(p):
    import numpy as np
    import pandas as pd

    ncols = len(p["mask"])
    df = pd.DataFrame({f"c{i}": p["values"] for i in range(ncols)}, dtype=p["dtype"])
    raw = p["mask"]
    if p["mask_box"] == "ndarray":
        mask = np.array(raw, dtype=bool)
    elif p["mask_box"] == "index":
        mask = pd.Index(raw, dtype=bool)
    elif p["mask_box"] == "ea":
        mask = pd.array(raw, dtype="boolean")
    elif p["mask_box"] == "series":
        mask = pd.Series(raw, index=df.columns)
    else:
        mask = list(raw)

    val = _scalar(p["value"])
    if p["op"] == "loc":
        rows = slice(None) if p["rows"] == "all" else slice(0, 1)
        df.loc[rows, mask] = val
    else:
        rows = slice(None) if p["rows"] == "all" else slice(0, 2)
        df.iloc[rows, mask] = val

    return [[str(v) for v in df.iloc[:, j].tolist()] for j in range(ncols)]


def _fmt_cell(val, dtype):
    if val in ("NA", "nan", None):
        return "nan" if dtype == "float64" else "<NA>"
    if dtype in ("Float64", "Float32", "float64"):
        return str(float(val))
    return str(val)


def expected(p):
    # Assigning with a boolean column mask updates only columns where mask[j] is True
    # across the selected row slice, leaving unselected columns untouched.
    ncols = len(p["mask"])
    nrows = len(p["values"])
    hit_rows = range(nrows) if p["rows"] == "all" else range(min(2, nrows))
    out = []
    for j in range(ncols):
        col = [_fmt_cell(v, p["dtype"]) for v in p["values"]]
        if p["mask"][j]:
            fill = _fmt_cell(p["value"], p["dtype"])
            for r in hit_rows:
                col[r] = fill
        out.append(col)
    return out
