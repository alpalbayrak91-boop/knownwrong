"""pandas groupby(categorical, dropna=False) drops the NaN group (GH#36327)."""


def cases():
    return [
        ("sum, one NaN category", True,
         {"values": [1.0, 1.0, 1.0, 1.0], "cats": ["a", "b", "c", None], "agg": "sum", "dropna": False}),
        ("sum, two NaN rows", True,
         {"values": [2.0, 3.0, 5.0, 7.0, 11.0], "cats": ["a", "b", None, "a", None], "agg": "sum", "dropna": False}),
        ("count, NaN category", True,
         {"values": [1.0, 2.0, 3.0, 4.0], "cats": ["x", None, "x", None], "agg": "count", "dropna": False}),
        ("mean, NaN category", True,
         {"values": [1.0, 2.0, 3.0, 4.0], "cats": ["x", None, "x", None], "agg": "mean", "dropna": False}),
        ("DataFrame.groupby sum, NaN category", True,
         {"values": [1.0, 2.0, 3.0], "cats": ["a", None, "b"], "agg": "sum", "dropna": False, "df_mode": True}),
        ("unused category with observed=False", True,
         {"values": [1.0, 2.0, 3.0], "cats": ["a", None, "a"], "categories": ["a", "b"], "agg": "sum", "dropna": False, "observed": False}),
        ("all-NaN categorical, sum", True,
         {"values": [2.0, 3.0], "cats": [None, None], "agg": "sum", "dropna": False}),
        ("sum, dropna=True keeps dropping NaN", False,
         {"values": [1.0, 1.0, 1.0, 1.0], "cats": ["a", "b", "c", None], "agg": "sum", "dropna": True}),
        ("sum, no NaN in categories", False,
         {"values": [1.0, 2.0, 3.0], "cats": ["a", "b", "a"], "agg": "sum", "dropna": False}),
        ("sum, object grouper with NaN", False,
         {"values": [1.0, 2.0, 3.0], "cats": ["a", None, "a"], "agg": "sum", "dropna": False, "grouper_kind": "object"}),
    ]


def expected(p):
    groups = {}
    for v, c in zip(p["values"], p["cats"]):
        if c is None and p["dropna"]:
            continue
        groups.setdefault(c, []).append(v)
    out = {}
    agg = p["agg"]
    for key, vals in groups.items():
        if agg == "sum":
            out[key] = float(sum(vals))
        elif agg == "count" or agg == "size":
            out[key] = float(len(vals))
        elif agg == "mean":
            out[key] = float(sum(vals)) / len(vals)
        elif agg == "min":
            out[key] = float(min(vals))
        elif agg == "max":
            out[key] = float(max(vals))
    kind = p.get("grouper_kind")
    if kind is None:
        kind = "object" if p.get("as_object") else "cat"
    if kind != "object" and not p.get("observed", False) and p.get("categories"):
        for cat in p["categories"]:
            if cat not in out:
                if agg in ("sum", "count", "size"):
                    out[cat] = 0.0
                else:
                    out[cat] = "NaN"
    return out


def _make_grouper(p, force_object=False):
    import pandas as pd

    kind = p.get("grouper_kind")
    if kind is None:
        kind = "object" if p.get("as_object") else "cat"
    if force_object or kind == "object":
        return pd.Series(p["cats"], dtype=object)
    ordered = p.get("ordered", False)
    categories = p.get("categories")
    if kind == "cat_series":
        return pd.Series(pd.Categorical(p["cats"], categories=categories, ordered=ordered))
    if kind == "cat_index":
        return pd.CategoricalIndex(p["cats"], categories=categories, ordered=ordered)
    return pd.Categorical(p["cats"], categories=categories, ordered=ordered)


def observed(p):
    import pandas as pd

    grouper = _make_grouper(p)
    agg = p["agg"]
    dropna = p["dropna"]
    observed_flag = p.get("observed", False)
    sort_flag = p.get("sort", True)
    if p.get("df_mode"):
        df = pd.DataFrame({"g": grouper, "v": pd.Series(p["values"], dtype=float)})
        res = getattr(df.groupby("g", dropna=dropna, observed=observed_flag, sort=sort_flag), agg)()
        items = res.items() if agg == "size" else res["v"].items()
    else:
        values = pd.Series(p["values"], dtype=float)
        res = getattr(values.groupby(grouper, dropna=dropna, observed=observed_flag, sort=sort_flag), agg)()
        items = res.items()
    return {None if pd.isna(k) else k: ("NaN" if pd.isna(v) else float(v)) for k, v in items}
