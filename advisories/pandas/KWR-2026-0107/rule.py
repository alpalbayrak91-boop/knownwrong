import random


def sample(rng: random.Random):
    n = rng.randint(0, 5)
    pool = ["a", "b", "c", None]
    cats = [rng.choice(pool) for _ in range(n)]
    values = [float(rng.randint(1, 10)) for _ in range(n)]
    return {
        "values": values,
        "cats": cats,
        "agg": rng.choice(["sum", "count", "mean", "size", "min", "max"]),
        "dropna": rng.choice([False, False, True]),
        "grouper_kind": rng.choice(["cat", "cat_series", "cat_index", "object"]),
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

    grouper = pd.Series(p["cats"], dtype=object)
    agg = p["agg"]
    dropna = p["dropna"]
    sort_flag = p.get("sort", True)
    if p.get("df_mode"):
        df = pd.DataFrame({"g": grouper, "v": pd.Series(p["values"], dtype=float)})
        res = getattr(df.groupby("g", dropna=dropna, sort=sort_flag), agg)()
        if agg == "size":
            return {None if pd.isna(k) else k: float(v) for k, v in res.items()}
        return {None if pd.isna(k) else k: float(v) for k, v in res["v"].items()}
    values = pd.Series(p["values"], dtype=float)
    res = getattr(values.groupby(grouper, dropna=dropna, sort=sort_flag), agg)()
    return {None if pd.isna(k) else k: float(v) for k, v in res.items()}
