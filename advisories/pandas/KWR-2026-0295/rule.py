from itertools import product
import random


def sample(rng: random.Random):
    op = rng.choice(["df_cols", "df_rows", "df_set_cols", "df_set_rows", "get_locs"])
    nlevels = rng.choice([2, 3, 4])
    has_tuple_lvl = rng.random() < 0.75
    tuple_pos = rng.randrange(nlevels) if has_tuple_lvl else -1

    levels = []
    for j in range(nlevels):
        if j == tuple_pos:
            levels.append(rng.choice([
                [[0, 1], [1, 0]],
                [[2, 3], [3, 4]],
                [["u", "v"], ["v", "w"]],
            ]))
        elif j == 0:
            levels.append(["a", "b"])
        elif j == 1:
            levels.append(["x", "y"])
        else:
            levels.append([0, 1])

    key_len = nlevels if (op == "get_locs" or rng.random() < 0.65) else rng.randint(2, nlevels)
    slice_prob = 0.45 if op in ("df_set_cols", "df_set_rows") else 0.25
    key = []
    for j in range(key_len):
        if rng.random() < slice_prob:
            key.append(":")
        else:
            key.append(rng.choice(levels[j]))
    if all(k == ":" for k in key):
        key[0] = rng.choice(levels[0])

    return {"op": op, "levels": levels, "key": key}


def _to_tuple(v):
    return tuple(v) if isinstance(v, list) else v


def applies(p):
    if not any(isinstance(k, list) for k in p["key"]):
        return False
    if p["op"] in ("df_set_cols", "df_set_rows") and ":" not in p["key"]:
        return False
    levels = [[_to_tuple(v) for v in lvl] for lvl in p["levels"]]
    key = [_to_tuple(v) for v in p["key"]]
    return any(all(k == ":" or k == val for k, val in zip(key, entry)) for entry in product(*levels))


def workaround(p):
    import pandas as pd

    levels = [[_to_tuple(v) for v in level] for level in p["levels"]]
    mi = pd.MultiIndex.from_product(levels)
    lvls = [i for i, k in enumerate(p["key"]) if k != ":"]
    vals = tuple(_to_tuple(k) for k in p["key"] if k != ":")
    if len(vals) == 1:
        vals, lvls = vals[0], lvls[0]

    if p["op"] == "df_cols":
        df = pd.DataFrame([list(range(len(mi)))], columns=mi)
        sel = df.xs(vals, level=lvls, axis=1)
        return [int(v) for v in (sel.iloc[0].tolist() if isinstance(sel, pd.DataFrame) else sel.tolist())]
    if p["op"] == "df_rows":
        df = pd.DataFrame({"v": list(range(len(mi)))}, index=mi)
        sel = df.xs(vals, level=lvls, axis=0)
        return [int(v) for v in (sel["v"].tolist() if isinstance(sel, pd.DataFrame) else [sel["v"]])]

    s = pd.Series(list(range(len(mi))), index=mi)
    sel = s.xs(vals, level=lvls)
    pos = [int(v) for v in (sel.tolist() if isinstance(sel, pd.Series) else [sel])]
    if p["op"] == "get_locs":
        return pos
    if p["op"] == "df_set_cols":
        df = pd.DataFrame([list(range(len(mi)))], columns=mi)
        df.iloc[:, pos] = 99
        return [int(v) for v in df.iloc[0].tolist()]
    df = pd.DataFrame({"v": list(range(len(mi)))}, index=mi)
    df.iloc[pos, 0] = 99
    return [int(v) for v in df["v"].tolist()]
