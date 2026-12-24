import random


def sample(rng: random.Random):
    n = rng.randint(0, 5)
    pool = ["a", "b", "c", None]
    cats = [rng.choice(pool) for _ in range(n)]
    values = [float(rng.randint(1, 10)) for _ in range(n)]
    grouper_kind = rng.choice(["cat", "cat_series", "cat_index", "object"])
    categories = None
    if grouper_kind != "object" and rng.random() < 0.35:
        categories = ["a", "b", "c", "unused"]
    return {
        "values": values,
        "cats": cats,
        "categories": categories,
        "agg": rng.choice(["sum", "count", "mean", "size", "min", "max"]),
        "dropna": rng.choice([False, False, True]),
        "grouper_kind": grouper_kind,
        "ordered": rng.choice([False, True]),
        "observed": rng.choice([False, True]),
        "sort": rng.choice([True, False]),
        "df_mode": rng.choice([False, True]),
    }


def applies(p):
    if p["dropna"]:
        return False
    kind = p.get("grouper_kind")
    if kind is None:
        kind = "object" if p.get("as_object") else "cat"
    if kind == "object":
        return False
    return None in p["cats"]


def workaround(p):
    import pandas as pd

    sentinel = "__MISSING__"
    kind = p.get("grouper_kind")
    if kind is None:
        kind = "object" if p.get("as_object") else "cat"
    agg = p["agg"]
    dropna = p["dropna"]
    observed_flag = p.get("observed", False)
    sort_flag = p.get("sort", True)

    if kind == "object":
        grouper = pd.Series(p["cats"], dtype=object)
    else:
        cat = pd.Categorical(p["cats"], categories=p.get("categories"), ordered=p.get("ordered", False))
        if not dropna and pd.isna(cat).any():
            cat = cat.add_categories([sentinel]).fillna(sentinel)
        if kind == "cat_series":
            grouper = pd.Series(cat)
        elif kind == "cat_index":
            grouper = pd.CategoricalIndex(cat)
        else:
            grouper = cat

    if p.get("df_mode"):
        df = pd.DataFrame({"g": grouper, "v": pd.Series(p["values"], dtype=float)})
        res = getattr(df.groupby("g", dropna=dropna, observed=observed_flag, sort=sort_flag), agg)()
        items = res.items() if agg == "size" else res["v"].items()
    else:
        values = pd.Series(p["values"], dtype=float)
        res = getattr(values.groupby(grouper, dropna=dropna, observed=observed_flag, sort=sort_flag), agg)()
        items = res.items()
    return {
        (None if (pd.isna(k) or k == sentinel) else k): ("NaN" if pd.isna(v) else float(v))
        for k, v in items
    }
