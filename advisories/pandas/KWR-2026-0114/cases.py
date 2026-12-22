"""pandas: DataFrameGroupBy.nth(dropna='any'/'all') ignores the column selection."""


def cases():
    return [
        ("dropna=any, selection [b]", True,
         {"a": [1, 1, 2], "b": [3.0, 4.0, 5.0], "c": [6.0, 7.0, 8.0], "sel": ["b"], "n": 0, "dropna": "any"}),
        ("dropna=all, selection [b]", True,
         {"a": [1, 1, 2], "b": [3.0, 4.0, 5.0], "c": [6.0, 7.0, 8.0], "sel": ["b"], "n": 0, "dropna": "all"}),
        ("dropna=any, selection [b, c]", True,
         {"a": [1, 1, 2], "b": [3.0, 4.0, 5.0], "c": [6.0, 7.0, 8.0], "sel": ["b", "c"], "n": 1, "dropna": "any"}),
        ("dropna=None, selection [b]", False,
         {"a": [1, 1, 2], "b": [3.0, 4.0, 5.0], "c": [6.0, 7.0, 8.0], "sel": ["b"], "n": 0, "dropna": None}),
        ("dropna=any, no selection", False,
         {"a": [1, 1, 2], "b": [3.0, 4.0, 5.0], "c": [6.0, 7.0, 8.0], "sel": None, "n": 0, "dropna": "any"}),
        ("dropna=all, no selection", False,
         {"a": [1, 1, 2], "b": [3.0, 4.0, 5.0], "c": [6.0, 7.0, 8.0], "sel": None, "n": 1, "dropna": "all"}),
    ]


def expected(p):
    # nth(n) keeps, for each group, the row at position n among the rows that survive the
    # dropna filter applied to the *selected* columns. The result has only the selected
    # columns (or all columns when no selection was made), indexed by the original labels.
    a, b, c = p["a"], p["b"], p["c"]
    cols = p["sel"] if p["sel"] is not None else ["a", "b", "c"]
    data = {"a": a, "b": b, "c": c}
    groups = {}
    for i, key in enumerate(a):
        groups.setdefault(key, []).append(i)
    rows = []
    for key in sorted(groups):
        idx = groups[key]
        if p["dropna"] == "any":
            idx = [i for i in idx if all(data[col][i] == data[col][i] for col in cols)]
        elif p["dropna"] == "all":
            idx = [i for i in idx if any(data[col][i] == data[col][i] for col in cols)]
        if p["n"] < len(idx):
            rows.append(idx[p["n"]])
    return {"columns": list(cols), "index": rows,
            "values": [[float(data[col][i]) for col in cols] for i in rows]}


def observed(p):
    import pandas as pd
    df = pd.DataFrame({"a": p["a"], "b": p["b"], "c": p["c"]})
    gb = df.groupby("a") if p["sel"] is None else df.groupby("a")[p["sel"]]
    res = gb.nth(p["n"], dropna=p["dropna"])
    return {"columns": [str(col) for col in res.columns],
            "index": [int(i) for i in res.index],
            "values": [[float(v) for v in row] for row in res.to_numpy().tolist()]}
