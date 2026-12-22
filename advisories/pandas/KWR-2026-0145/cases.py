"""pandas.Series.unstack(sort=False) misplaces values when outer MultiIndex groups are interleaved."""


def cases():
    return [
        ("interleaved outer groups, missing cells", True,
         {"rows": ["t", "r", "s", "z", "v", "r"],
          "cols": ["z", "a", "z", "a", "a", "z"],
          "vals": [1.0, 5.0, 2.0, 2.0, 4.0, 3.0], "sort": False}),
        ("interleaved outer groups, full two-by-two grid", True,
         {"rows": ["b", "a", "b", "a"], "cols": ["y", "x", "x", "y"],
          "vals": [1.0, 2.0, 3.0, 4.0], "sort": False}),
        ("interleaved outer groups, three columns", True,
         {"rows": ["c", "a", "b", "c", "a"], "cols": ["z", "y", "x", "x", "z"],
          "vals": [1.0, 2.0, 3.0, 4.0, 5.0], "sort": False}),
        ("contiguous sorted outer groups, sort=False", False,
         {"rows": ["a", "a", "b", "b"], "cols": ["x", "y", "x", "y"],
          "vals": [1.0, 2.0, 3.0, 4.0], "sort": False}),
        ("same interleaved input but sort=True", False,
         {"rows": ["t", "r", "s", "z", "v", "r"],
          "cols": ["z", "a", "z", "a", "a", "z"],
          "vals": [1.0, 5.0, 2.0, 2.0, 4.0, 3.0], "sort": True}),
        ("full grid with interleaving but sort=True", False,
         {"rows": ["b", "a", "b", "a"], "cols": ["y", "x", "x", "y"],
          "vals": [1.0, 2.0, 3.0, 4.0], "sort": True}),
    ]


def observed(p):
    import pandas as pd
    mi = pd.MultiIndex.from_arrays([p["rows"], p["cols"]])
    sr = pd.Series(p["vals"], index=mi)
    df = sr.unstack(sort=p["sort"])
    return {
        "index": [str(i) for i in df.index],
        "columns": [str(c) for c in df.columns],
        "values": [
            [None if pd.isna(v) else float(v) for v in row]
            for row in df.to_numpy()
        ],
    }


def expected(p):
    # Series.unstack is documented to "Unstack, also known as pivot, Series with
    # MultiIndex to produce DataFrame." Thus each cell is the value stored under
    # its (row label, column label) pair, or missing if that pair is absent.
    # sort=True orders labels lexicographically; sort=False preserves their
    # order of first appearance. Neither option changes which value matches a key.
    rows, cols, vals = p["rows"], p["cols"], p["vals"]
    if p["sort"]:
        row_labels = sorted(set(rows))
        col_labels = sorted(set(cols))
    else:
        row_labels = list(dict.fromkeys(rows))
        col_labels = list(dict.fromkeys(cols))

    cell = {}
    for r, c, v in zip(rows, cols, vals):
        cell[(r, c)] = float(v)
    return {
        "index": row_labels,
        "columns": col_labels,
        "values": [
            [cell.get((r, c)) for c in col_labels]
            for r in row_labels
        ],
    }
