"""On Python 3.12+, slice is hashable so DataFrame.__getitem__ treats row slices as MultiIndex column keys."""


def cases():
    return [
        ("df.join, both level-1 labels empty", True,
         {"fn": "df.join", "how": "left", "left": [["A", ""]], "right": [["B", ""]], "index": ["x", "y", "z"]}),
        ("df.join, empty level-1 label on left only", True,
         {"fn": "df.join", "how": "left", "left": [["A", ""]], "right": [["B", "b"]], "index": ["x", "y"]}),
        ("df.join, empty level-1 label on right only", True,
         {"fn": "df.join", "how": "inner", "left": [["A", "a"]], "right": [["B", ""]], "index": ["x", "y"]}),
        ("merge, empty level-1 label on right", True,
         {"fn": "merge", "how": "outer", "left": [["A", "a"]], "right": [["B", ""]], "index": ["x", "y"]}),
        ("df[:], 2-level MultiIndex columns", True,
         {"fn": "df[:]", "left": [["A", "a"], ["B", "b"]], "index": ["x", "y", "z"]}),
        ("df['x':'y'], string MultiIndex columns", True,
         {"fn": "df[:]", "slice": ["x", "y"], "left": [["A", "a"], ["B", "b"]], "index": ["x", "y", "z"]}),
        ("df.join, non-empty level-1 labels", False,
         {"fn": "df.join", "how": "left", "left": [["A", "a"]], "right": [["B", "b"]], "index": ["x", "y", "z"]}),
        ("df.join, empty level-0 label only", False,
         {"fn": "df.join", "how": "left", "left": [["", "a"]], "right": [["", "b"]], "index": ["x", "y"]}),
        ("df.join, 3-level MultiIndex with empty level-2", False,
         {"fn": "df.join", "how": "left", "left": [["A", "a", ""]], "right": [["B", "b", ""]], "index": ["x", "y"]}),
        ("df.join, plain string columns", False,
         {"fn": "df.join", "how": "left", "left": ["A"], "right": ["B"], "index": ["x", "y", "z"]}),
        ("df[:], plain string columns", False,
         {"fn": "df[:]", "left": ["A", "B"], "index": ["x", "y", "z"]}),
    ]


def _make_df(pd, cols, index, start=1):
    if isinstance(cols[0], list):
        c_tuples = [tuple(c) for c in cols]
        return pd.DataFrame({c: list(range(start, start + len(index))) for c in c_tuples}, index=index)
    return pd.DataFrame({c: list(range(start, start + len(index))) for c in cols}, index=index)


def observed(p):
    import pandas as pd

    fn = p["fn"]
    df1 = _make_df(pd, p["left"], p["index"], start=1)
    if fn == "df[:]":
        sl = p.get("slice")
        res = df1[slice(*sl)] if sl is not None else df1[:]
        if isinstance(res, pd.Series):
            return ["Series:" + str(res.name)]
        return [str(c) for c in res.columns]
    df2 = _make_df(pd, p["right"], p["index"], start=11)
    how = p.get("how", "left")
    if fn == "merge":
        res = pd.merge(df1, df2, left_index=True, right_index=True, how=how)
    else:
        res = df1.join(df2, how=how)
    return [str(c) for c in res.columns]


def expected(p):
    def fmt(cols):
        if isinstance(cols[0], list):
            return [str(tuple(c)) for c in cols]
        return [str(c) for c in cols]

    if p["fn"] == "df[:]":
        return fmt(p["left"])
    return fmt(p["left"]) + fmt(p["right"])
