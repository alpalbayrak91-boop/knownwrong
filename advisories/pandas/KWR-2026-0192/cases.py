"""pandas 1.1.0: GroupBy.agg with a list of row-preserving functions reindexes to group keys."""


def cases():
    return [
        ("df dict ['cummax', 'cumsum'], two groups", True,
         {"mode": "df_dict", "keys": [1, 1, 2, 2], "vals": [3, 1, 5, 2], "funcs": ["cummax", "cumsum"]}),
        ("series list ['cumsum'], two groups", True,
         {"mode": "s_list", "keys": [1, 1, 2, 2], "vals": [3, 1, 5, 2], "funcs": ["cumsum"]}),
        ("df list ['cummin', 'cumprod'], unequal groups", True,
         {"mode": "df_list", "keys": [1, 1, 1, 2, 2], "vals": [4, 2, 3, 1, 6], "funcs": ["cummin", "cumprod"]}),
        ("df dict ['cumsum'] 1-per-group keys=[10, 20] != index [0, 1]", True,
         {"mode": "df_dict", "keys": [10, 20], "vals": [3, 5], "funcs": ["cumsum"]}),
        ("df dict bare 'cumsum' string", False,
         {"mode": "df_bare", "keys": [1, 1, 2, 2], "vals": [3, 1, 5, 2], "funcs": ["cumsum"]}),
        ("df dict ['sum', 'max'] scalar reductions", False,
         {"mode": "df_dict", "keys": [1, 1, 2, 2], "vals": [3, 1, 5, 2], "funcs": ["sum", "max"]}),
        ("df dict ['cumsum'] 1-per-group keys=[0, 1] == index [0, 1]", False,
         {"mode": "df_dict", "keys": [0, 1], "vals": [3, 5], "funcs": ["cumsum"]}),
    ]


def observed(p):
    import pandas as pd

    df = pd.DataFrame({"k": p["keys"], "v": p["vals"]})
    gb = df.groupby("k")
    mode, funcs = p["mode"], p["funcs"]
    if mode == "df_dict":
        res = gb.agg({"v": funcs})
    elif mode == "df_list":
        res = gb.agg(funcs)
    elif mode == "s_list":
        res = gb["v"].agg(funcs)
    elif mode == "df_bare":
        res = gb.agg({"v": funcs[0]})
    elif mode == "s_bare":
        res = gb["v"].agg(funcs[0]).to_frame()
    else:
        raise ValueError(mode)
    idx = [int(x) for x in res.index.tolist()]
    rows = [[None if pd.isna(x) else float(x) for x in row] for row in res.to_numpy().tolist()]
    return (idx, rows)


def _apply_row_func(prefix, func):
    if func == "cumsum":
        return float(sum(prefix))
    if func == "cummax":
        return float(max(prefix))
    if func == "cummin":
        return float(min(prefix))
    if func == "cumprod":
        prod = 1
        for x in prefix:
            prod *= x
        return float(prod)
    raise ValueError(func)


def expected(p):
    keys, vals, funcs = p["keys"], p["vals"], p["funcs"]
    if funcs[0] in ("cumsum", "cummax", "cummin", "cumprod"):
        rows = []
        for i, key in enumerate(keys):
            prefix = [vals[j] for j in range(i + 1) if keys[j] == key]
            rows.append([_apply_row_func(prefix, f) for f in funcs])
        return (list(range(len(keys))), rows)

    uniq = sorted(set(keys))
    rows = []
    for key in uniq:
        grp = [v for k, v in zip(keys, vals) if k == key]
        row = []
        for f in funcs:
            if f == "sum":
                row.append(float(sum(grp)))
            elif f == "max":
                row.append(float(max(grp)))
            else:
                row.append(float(min(grp)))
        rows.append(row)
    return (uniq, rows)
