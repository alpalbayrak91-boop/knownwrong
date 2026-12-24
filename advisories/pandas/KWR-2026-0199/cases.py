"""Column selection on a 2D Period block returns column 0's values for every selected column."""


def cases():
    base = [[0, "s1", 2021], [0, "s2", 2022], [0, "s3", 2023]]
    return [
        ("unstack period, reindex s2", True,
         {"source": "unstack", "op": "reindex", "rows": base, "cols": ["s2"], "as_str": False}),
        ("pivot period, __getitem__ [s2, s3]", True,
         {"source": "pivot", "op": "getitem", "rows": base, "cols": ["s2", "s3"], "as_str": False}),
        ("transpose period, iloc [2, 1]", True,
         {"source": "transpose", "op": "iloc", "rows": base, "cols": ["s3", "s2"], "as_str": False}),
        ("unstack period, drop s1", True,
         {"source": "unstack", "op": "drop", "rows": base, "cols": ["s2", "s3"], "as_str": False}),
        ("dict-constructed period df, reindex s2", False,
         {"source": "dict", "op": "reindex", "rows": base, "cols": ["s2"], "as_str": False}),
        ("unstack period, only column 0 selected", False,
         {"source": "unstack", "op": "reindex", "rows": base, "cols": ["s1"], "as_str": False}),
        ("unstack string values, reindex s2", False,
         {"source": "unstack", "op": "reindex", "rows": base, "cols": ["s2"], "as_str": True}),
    ]


def _build_frame(pd, p):
    a_labels = sorted({r[0] for r in p["rows"]})
    b_labels = sorted({r[1] for r in p["rows"]})
    table = {(r[0], r[1]): r[2] for r in p["rows"]}
    if p["source"] == "dict":
        data = {}
        for b in b_labels:
            vals = [table.get((a, b)) for a in a_labels]
            if p["as_str"]:
                data[b] = pd.Series([None if v is None else str(v) for v in vals], index=a_labels)
            else:
                data[b] = pd.Series(
                    [pd.NaT if v is None else pd.Period(v, freq="Y") for v in vals],
                    index=a_labels,
                )
        return pd.DataFrame(data)
    if p["source"] == "transpose":
        data = {}
        for a in a_labels:
            vals = [table.get((a, b)) for b in b_labels]
            if p["as_str"]:
                data[a] = pd.Series([None if v is None else str(v) for v in vals], index=b_labels)
            else:
                data[a] = pd.Series(
                    [pd.NaT if v is None else pd.Period(v, freq="Y") for v in vals],
                    index=b_labels,
                )
        return pd.DataFrame(data).T
    df = pd.DataFrame(p["rows"], columns=["A", "B", "C"])
    if p["as_str"]:
        df["C"] = df["C"].astype(str)
    else:
        df["C"] = [pd.Period(y, freq="Y") for y in df["C"]]
    if p["source"] == "pivot":
        return df.pivot(index="A", columns="B", values="C")
    return df.set_index(["A", "B"])["C"].unstack("B")


def _select(df, p):
    op = p["op"]
    cols = p["cols"]
    if op == "reindex":
        return df.reindex(columns=cols)
    if op == "getitem":
        return df[cols]
    if op == "loc":
        return df.loc[:, cols]
    if op == "iloc":
        pos = [list(df.columns).index(c) for c in cols]
        return df.iloc[:, pos]
    if op == "take":
        pos = [list(df.columns).index(c) for c in cols]
        return df.take(pos, axis=1)
    if op == "drop":
        to_drop = [c for c in df.columns if c not in cols]
        return df.drop(columns=to_drop)
    raise ValueError(op)


def _extract(out, as_str):
    res = {}
    for c in out.columns:
        vals = []
        for v in out[c].tolist():
            if v is None or v != v:
                vals.append(None)
            elif as_str:
                vals.append(str(v))
            else:
                vals.append(int(v.year))
        res[str(c)] = vals
    return res


def observed(p):
    import pandas as pd

    df = _build_frame(pd, p)
    out = _select(df, p)
    return _extract(out, p["as_str"])


def expected(p):
    a_labels = sorted({r[0] for r in p["rows"]})
    table = {(r[0], r[1]): r[2] for r in p["rows"]}
    res = {}
    for col in p["cols"]:
        vals = []
        for a in a_labels:
            val = table.get((a, col))
            if val is None:
                vals.append(None)
            elif p["as_str"]:
                vals.append(str(val))
            else:
                vals.append(int(val))
        res[str(col)] = vals
    return res
