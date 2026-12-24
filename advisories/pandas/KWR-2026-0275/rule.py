import random

OPS = ("s_loc_get", "s_item_get", "s_loc_set", "df_loc_get", "df_cols_get", "df_loc_set")


def sample(rng: random.Random):
    op = rng.choice(OPS)
    box = rng.choice(["list", "ndarray", "index"])
    categorical = rng.random() < 0.8
    scalar = (op in ("s_loc_get", "s_loc_set", "df_loc_get", "df_cols_get", "df_loc_set")) and (rng.random() < 0.18)
    use_int = rng.random() < 0.4

    universe = [10, 20, 30, 40] if use_int else ["a", "b", "c", "d"]
    mode = rng.choice(["unused_before", "unused_middle", "unused_end", "permuted_all", "exact_all"])
    if mode == "unused_before":
        categories = list(universe)
        levels0 = universe[1:]
    elif mode == "unused_middle":
        categories = list(universe)
        levels0 = [universe[0], universe[2], universe[3]]
    elif mode == "unused_end":
        categories = list(universe)
        levels0 = universe[:3]
    elif mode == "permuted_all":
        levels0 = universe[:3]
        categories = [universe[2], universe[0], universe[1]]
    else:
        levels0 = universe[:3]
        categories = universe[:3]

    # Pick valid present labels; when categorical and non-scalar, pick from labels present in BOTH levels0
    # and categories[:len(levels0)] so we test silent wrong results rather than loud KeyErrors.
    reachable = [x for x in levels0 if x in categories[:len(levels0)]] if (categorical and not scalar) else list(levels0)
    k_len = 1 if scalar else rng.randint(1, min(2, len(reachable)))
    key = rng.sample(reachable, k=k_len)

    data = [(i + 1) * 100 + rng.randint(1, 9) for i in range(len(levels0))]
    set_val = 999
    return {
        "op": op,
        "box": box,
        "categorical": categorical,
        "scalar": scalar,
        "levels0": levels0,
        "categories": categories,
        "data": data,
        "key": key,
        "set_val": set_val,
    }


def applies(p):
    if not p["categorical"] or p.get("scalar"):
        return False
    lev = p["levels0"]
    cats_head = p["categories"][:len(lev)]
    if any(k not in cats_head for k in p["key"]):
        return False
    return any(cats_head.index(k) != lev.index(k) for k in p["key"])


def workaround(p):
    import numpy as np
    import pandas as pd

    lev0 = pd.CategoricalIndex(p["levels0"], categories=p["categories"]) if p["categorical"] else pd.Index(p["levels0"])
    pos = list(range(len(p["levels0"])))
    mi = pd.MultiIndex(levels=[lev0, pos], codes=[pos, pos], names=["p", "x"])
    clean_mi = mi.set_levels(pd.Index(mi.levels[0].to_numpy()), level=0)

    if p.get("scalar"):
        key = p["key"][0]
    elif p["box"] == "ndarray":
        key = np.array(p["key"])
    elif p["box"] == "index":
        key = pd.Index(p["key"])
    else:
        key = list(p["key"])

    op = p["op"]
    if op == "s_loc_get":
        s = pd.Series(p["data"], index=clean_mi)
        return [int(v) for v in s.loc[key].tolist()]
    if op == "s_item_get":
        s = pd.Series(p["data"], index=clean_mi)
        return [int(v) for v in s[key].tolist()]
    if op == "s_loc_set":
        s = pd.Series(p["data"], index=clean_mi)
        s.loc[key] = p["set_val"]
        return [int(v) for v in s.tolist()]
    if op == "df_loc_get":
        df = pd.DataFrame({"v": p["data"]}, index=clean_mi)
        return [int(v) for v in df.loc[key, "v"].tolist()]
    if op == "df_cols_get":
        df = pd.DataFrame([p["data"]], columns=clean_mi)
        return [int(v) for v in df.loc[:, key].iloc[0].tolist()]
    df = pd.DataFrame({"v": p["data"]}, index=clean_mi)
    df.loc[key, "v"] = p["set_val"]
    return [int(v) for v in df["v"].tolist()]
