"""pandas: .loc with a scalar level-0 MultiIndex key ignores the order of a list-like indexer on a later level."""
from itertools import product


def cases():
    idx2 = [["a", 0], ["a", 1], ["a", 2], ["b", 0]]
    idx3 = [["a", "x", 0], ["a", "x", 1], ["a", "y", 0], ["b", "x", 0]]
    return [
        ("df set, reversed level-1 list", True,
         {"target": "df_rows", "op": "set", "index": idx2, "key": ["a", [1, 0]],
          "box": "list", "col_sel": "slice", "values": [[9, 10], [11, 12]]}),
        ("series get, rotated level-1 Index", True,
         {"target": "series", "op": "get", "index": idx2, "key": ["a", [2, 0, 1]],
          "box": "index", "col_sel": "slice", "values": None}),
        ("3-level df set, reversed middle level", True,
         {"target": "df_rows", "op": "set", "index": idx3, "key": ["a", ["y", "x"], 0],
          "box": "ndarray", "col_sel": "single", "values": [91, 81]}),
        ("df columns MultiIndex get, reversed level-1", True,
         {"target": "df_cols", "op": "get", "index": idx2, "key": ["a", [1, 0]],
          "box": "list", "col_sel": "slice", "values": None}),
        ("indexer already in MultiIndex order", False,
         {"target": "df_rows", "op": "set", "index": idx2, "key": ["a", [0, 1]],
          "box": "list", "col_sel": "slice", "values": [[9, 10], [11, 12]]}),
        ("list indexer on level 0", False,
         {"target": "df_rows", "op": "set", "index": idx2, "key": [["b", "a"], 0],
          "box": "list", "col_sel": "slice", "values": [[9, 10], [11, 12]]}),
        ("scalar assignment value", False,
         {"target": "series", "op": "set", "index": idx2, "key": ["a", [1, 0]],
          "box": "list", "col_sel": "slice", "values": 99}),
        ("plain non-MultiIndex, reversed list", False,
         {"target": "df_rows", "op": "set", "index": [[0], [1], [2], [3]], "key": [[3, 1]],
          "box": "list", "col_sel": "slice", "values": [[9, 10], [11, 12]]}),
    ]


def observed(p):
    import numpy as np
    import pandas as pd

    def wrap(seq):
        if p["box"] == "ndarray":
            return np.array(seq)
        if p["box"] == "index":
            return pd.Index(seq)
        return list(seq)

    n = len(p["index"])
    if len(p["index"][0]) == 1:
        idx = pd.Index([row[0] for row in p["index"]])
        key = wrap(p["key"][0])
    else:
        idx = pd.MultiIndex.from_tuples([tuple(row) for row in p["index"]])
        key = tuple(wrap(k) if isinstance(k, list) else k for k in p["key"])

    if p["target"] == "series":
        s = pd.Series([i * 10 + 1 for i in range(n)], index=idx)
        if p["op"] == "get":
            return [int(v) for v in s.loc[key].tolist()]
        s.loc[key] = p["values"]
        return [int(v) for v in s.tolist()]

    base = [[i * 10 + 1, i * 10 + 2] for i in range(n)]
    if p["target"] == "df_cols":
        df = pd.DataFrame([ [r[0] for r in base], [r[1] for r in base] ], columns=idx)
        if p["op"] == "get":
            return [[int(v) for v in row] for row in df.loc[:, key].values.tolist()]
        df.loc[:, key] = p["values"]
        return [[int(v) for v in row] for row in df.values.tolist()]

    df = pd.DataFrame(base, index=idx, columns=["c1", "c2"])
    cols = slice(None) if p["col_sel"] == "slice" else ("c1" if p["col_sel"] == "single" else ["c1", "c2"])
    if p["op"] == "get":
        sel = df.loc[key, cols]
        if p["col_sel"] == "single":
            return [int(v) for v in sel.tolist()]
        return [[int(v) for v in row] for row in sel.values.tolist()]
    df.loc[key, cols] = p["values"]
    return [[int(v) for v in row] for row in df.values.tolist()]


def expected(p):
    # .loc selects entries in the cartesian order of the requested label sequence,
    # and positional assignment writes values[k] to the k-th selected position.
    n = len(p["index"])
    if len(p["index"][0]) == 1:
        tuples = [(k,) for k in p["key"][0]]
        entries = [(r[0],) for r in p["index"]]
    else:
        parts = [k if isinstance(k, list) else [k] for k in p["key"]]
        tuples = list(product(*parts))
        entries = [tuple(r) for r in p["index"]]

    positions = [entries.index(t) for t in tuples]

    if p["target"] == "series":
        vals = [i * 10 + 1 for i in range(n)]
        if p["op"] == "get":
            return [vals[pos] for pos in positions]
        for k, pos in enumerate(positions):
            vals[pos] = p["values"] if isinstance(p["values"], int) else p["values"][k]
        return vals

    rows = [[i * 10 + 1, i * 10 + 2] for i in range(n)]
    if p["target"] == "df_cols":
        cols_mat = [[r[0] for r in rows], [r[1] for r in rows]]
        if p["op"] == "get":
            return [[cols_mat[0][pos] for pos in positions], [cols_mat[1][pos] for pos in positions]]
        for k, pos in enumerate(positions):
            if isinstance(p["values"], int):
                cols_mat[0][pos] = cols_mat[1][pos] = p["values"]
            else:
                cols_mat[0][pos] = p["values"][0][k]
                cols_mat[1][pos] = p["values"][1][k]
        return cols_mat

    if p["op"] == "get":
        if p["col_sel"] == "single":
            return [rows[pos][0] for pos in positions]
        return [list(rows[pos]) for pos in positions]

    for k, pos in enumerate(positions):
        v = p["values"]
        if isinstance(v, int):
            if p["col_sel"] == "single":
                rows[pos][0] = v
            else:
                rows[pos] = [v, v]
        elif p["col_sel"] == "single":
            rows[pos][0] = v[k]
        else:
            rows[pos] = list(v[k])
    return rows
