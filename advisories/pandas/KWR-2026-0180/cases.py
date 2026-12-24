"""Arrow-backed pandas Series and DataFrame columns misalign values when target index positions repeat."""


def cases():
    return [
        ("Series[idx], repeated key at front", True,
         {"dtype": "int64[pyarrow]", "op": "s_item", "box": "list",
          "data": [0, 1, 2, 3, 4], "idx": [0, 0, 1], "vals": [-1, -1, -2]}),
        ("Series.iloc, repeated non-max key at end of indexer", True,
         {"dtype": "float64[pyarrow]", "op": "s_iloc", "box": "ndarray",
          "data": [0.5, 1.5, 2.5, 3.5], "idx": [2, 0, 0], "vals": [9.5, 7.5, 7.5]}),
        ("DataFrame.loc, string[pyarrow] non-adjacent repeat", True,
         {"dtype": "string[pyarrow]", "op": "df_loc", "box": "index",
          "data": ["a", "b", "c", "d"], "idx": [1, 3, 1], "vals": ["x", "y", "x"]}),
        ("DataFrame.iloc, negative indices repeating non-max position", True,
         {"dtype": "bool[pyarrow]", "op": "df_iloc", "box": "list",
          "data": [False, False, False, False], "idx": [-3, -3, -1], "vals": [True, True, False]}),
        ("Series[idx], inconsistent values on repeated non-max key", True,
         {"dtype": "int64[pyarrow]", "op": "s_item", "box": "list",
          "data": [0, 1, 2, 3], "idx": [0, 0, 2], "vals": [-1, -9, -2]}),
        ("Series.iloc, mixed positive and negative index for same row", True,
         {"dtype": "int64[pyarrow]", "op": "s_iloc", "box": "list",
          "data": [0, 1, 2, 3], "idx": [1, -3, 2], "vals": [10, 10, 20]}),
        ("repeated key is the largest selected position", False,
         {"dtype": "int64[pyarrow]", "op": "s_item", "box": "list",
          "data": [0, 1, 2, 3], "idx": [2, 2, 0], "vals": [20, 20, 10]}),
        ("unique keys in reverse order", False,
         {"dtype": "int64[pyarrow]", "op": "s_iloc", "box": "ndarray",
          "data": [10, 20, 30, 40], "idx": [3, 1, 0], "vals": [7, 8, 9]}),
        ("scalar value with repeated non-max key", False,
         {"dtype": "int64[pyarrow]", "op": "s_loc", "box": "list",
          "data": [0, 1, 2, 3], "idx": [0, 0, 2], "vals": 99}),
        ("all larger selected positions share the repeated value", False,
         {"dtype": "string[pyarrow]", "op": "df_loc", "box": "list",
          "data": ["a", "b", "c", "d"], "idx": [0, 0, 2], "vals": ["x", "x", "x"]}),
    ]


def observed(p):
    import numpy as np
    import pandas as pd

    raw_idx = p["idx"]
    if p["box"] == "ndarray":
        idx = np.array(raw_idx)
    elif p["box"] == "index":
        idx = pd.Index(raw_idx)
    else:
        idx = list(raw_idx)

    s = pd.Series(p["data"], dtype=p["dtype"])
    if p["op"] == "s_item":
        s[idx] = p["vals"]
        out = s.tolist()
    elif p["op"] == "s_iloc":
        s.iloc[idx] = p["vals"]
        out = s.tolist()
    elif p["op"] == "s_loc":
        s.loc[idx] = p["vals"]
        out = s.tolist()
    else:
        df = pd.DataFrame({"a": s, "b": list(range(len(p["data"])))})
        if p["op"] == "df_iloc":
            df.iloc[idx, 0] = p["vals"]
        else:
            df.loc[idx, "a"] = p["vals"]
        out = df["a"].tolist()

    if p["dtype"].startswith("int"):
        return [int(v) for v in out]
    if p["dtype"].startswith("float"):
        return [float(v) for v in out]
    if p["dtype"].startswith("bool"):
        return [bool(v) for v in out]
    return [str(v) for v in out]


def expected(p):
    out = list(p["data"])
    n = len(out)
    seen = set()
    for k, i in enumerate(p["idx"]):
        pos = i + n if i < 0 else i
        if pos not in seen:
            seen.add(pos)
            out[pos] = p["vals"][k] if isinstance(p["vals"], list) else p["vals"]
    return out
