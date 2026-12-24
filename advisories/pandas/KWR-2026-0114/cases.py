"""pandas: DataFrameGroupBy.nth(dropna='any'/'all') ignores column selection when full-frame dropna drops no rows."""


def cases():
    return [
        ("dropna=any, selection [b]", True,
         {"a": [1, 1, 2], "b": [3.0, 4.0, 5.0], "c": [6.0, 7.0, 8.0], "sel": ["b"], "n": 0, "dropna": "any", "sort": True}),
        ("dropna=all, selection [b] with NA in b", True,
         {"a": [1, 1, 2], "b": [None, 4.0, 5.0], "c": [6.0, 7.0, 8.0], "sel": ["b"], "n": 0, "dropna": "all", "sort": True}),
        ("dropna=any, reordered all cols [c, b, a]", True,
         {"a": [1, 1, 2], "b": [3.0, 4.0, 5.0], "c": [6.0, 7.0, 8.0], "sel": ["c", "b", "a"], "n": -1, "dropna": "any", "sort": True}),
        ("dropna=None, selection [b]", False,
         {"a": [1, 1, 2], "b": [3.0, 4.0, 5.0], "c": [6.0, 7.0, 8.0], "sel": ["b"], "n": 0, "dropna": None, "sort": True}),
        ("SeriesGroupBy selection 'b', dropna=any", False,
         {"a": [1, 1, 2], "b": [None, 4.0, 5.0], "c": [6.0, 7.0, 8.0], "sel": "b", "n": 0, "dropna": "any", "sort": True}),
        ("dropna=any, no selection", False,
         {"a": [1, 1, 2], "b": [3.0, 4.0, 5.0], "c": [6.0, 7.0, 8.0], "sel": None, "n": 0, "dropna": "any", "sort": True}),
    ]


def _is_na(v):
    return v is None or v != v


def expected(p):
    a, b, c = p["a"], p["b"], p["c"]
    data = {"a": a, "b": b, "c": c}
    sel = p["sel"]
    is_series = isinstance(sel, str)
    cols = [sel] if is_series else (list(sel) if sel is not None else ["a", "b", "c"])
    groups = {}
    order = []
    for i, key in enumerate(a):
        if key not in groups:
            groups[key] = []
            order.append(key)
    for i, key in enumerate(a):
        groups[key].append(i)
    keys = sorted(order) if p.get("sort", True) else order
    selected_rows = []
    for key in keys:
        idx = groups[key]
        if p["dropna"] == "any":
            idx = [i for i in idx if all(not _is_na(data[col][i]) for col in cols)]
        elif p["dropna"] == "all":
            idx = [i for i in idx if any(not _is_na(data[col][i]) for col in cols)]
        n = p["n"]
        if -len(idx) <= n < len(idx):
            selected_rows.append(idx[n])
    selected_rows.sort()
    if is_series:
        return {"kind": "series", "name": sel, "index": selected_rows,
                "values": [None if _is_na(data[sel][i]) else float(data[sel][i]) for i in selected_rows]}
    return {"kind": "frame", "columns": cols, "index": selected_rows,
            "values": [[None if _is_na(data[col][i]) else float(data[col][i]) for col in cols] for i in selected_rows]}


def _format(res):
    import pandas as pd
    if isinstance(res, pd.Series):
        return {"kind": "series", "name": str(res.name), "index": [int(i) for i in res.index],
                "values": [None if pd.isna(v) else float(v) for v in res.tolist()]}
    return {"kind": "frame", "columns": [str(col) for col in res.columns],
            "index": [int(i) for i in res.index],
            "values": [[None if pd.isna(v) else float(v) for v in row] for row in res.to_numpy().tolist()]}


def observed(p):
    import pandas as pd
    df = pd.DataFrame({"a": p["a"], "b": p["b"], "c": p["c"]})
    gb = df.groupby("a", sort=p.get("sort", True))
    if p["sel"] is not None:
        gb = gb[p["sel"]]
    res = gb.nth(p["n"], dropna=p["dropna"])
    return _format(res)
