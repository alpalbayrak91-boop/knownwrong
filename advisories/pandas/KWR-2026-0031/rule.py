import random


def sample(rng: random.Random):
    kind = rng.choice(["df", "series", "index"])
    axis = rng.choice([0, 1]) if kind == "df" else 0
    n = rng.randint(1, 5)
    pool_type = rng.choice(["int", "int", "float", "str"])
    if pool_type == "int":
        pool = [-2, 0, 1, 3, 5, 9]
    elif pool_type == "float":
        pool = [-1.5, 0.0, 1.5, 2.5]
    else:
        pool = ["a", "b", "c", "d"]
    if rng.random() < 0.2:
        v = rng.choice(pool)
        idx = [v] * n
    else:
        idx = [rng.choice(pool) for _ in range(n)]
    level = rng.choice([0, [0]])
    asc = rng.choice([[False], [False], [True], False, True])
    return {"kind": kind, "idx": idx, "level": level, "asc": asc, "axis": axis}


def applies(p):
    if p["kind"] != "index" and p["level"] is None:
        return False
    if p["asc"] != [False]:
        return False
    return len(set(p["idx"])) >= 2


def workaround(p):
    import pandas as pd

    idx = pd.Index(p["idx"])
    asc = p["asc"][0] if isinstance(p["asc"], list) else p["asc"]
    k = p["kind"]
    if k == "index":
        out, _ = idx.sortlevel(ascending=asc)
        return out.tolist()
    if k == "series":
        s = pd.Series(range(len(idx)), index=idx)
        return s.sort_index(level=p["level"], ascending=asc).index.tolist()
    if p["axis"] == 1:
        df = pd.DataFrame([list(range(len(idx)))], columns=idx)
        return df.sort_index(axis=1, level=p["level"], ascending=asc).columns.tolist()
    df = pd.DataFrame({"v": range(len(idx))}, index=idx)
    return df.sort_index(axis=0, level=p["level"], ascending=asc).index.tolist()
