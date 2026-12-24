import random


def sample(rng: random.Random):
    mode = rng.choice(["df_dict", "df_list", "s_list", "df_bare", "s_bare"])
    kind = rng.choice(["cum", "cum", "scalar"])
    if kind == "cum":
        pool = ["cumsum", "cummax", "cummin", "cumprod"]
    else:
        pool = ["sum", "max", "min"]
    if mode in ("df_bare", "s_bare"):
        funcs = [rng.choice(pool)]
    else:
        k = rng.choice([1, 2])
        funcs = rng.sample(pool, k)
    if rng.random() < 0.2:
        # 1-per-group case, sometimes matching index 0..n-1
        n = rng.randint(2, 4)
        keys = list(range(n)) if rng.random() < 0.5 else [10 * (i + 1) for i in range(n)]
    else:
        n = rng.randint(3, 6)
        keys = [rng.choice([1, 2, 3]) for _ in range(n)]
    vals = [rng.randint(1, 6) for _ in range(len(keys))]
    return {"mode": mode, "keys": keys, "vals": vals, "funcs": funcs}


def applies(p):
    if p["mode"] in ("df_bare", "s_bare"):
        return False
    if p["funcs"][0] not in ("cumsum", "cummax", "cummin", "cumprod"):
        return False
    return sorted(set(p["keys"])) != list(range(len(p["keys"])))


def workaround(p):
    import pandas as pd

    df = pd.DataFrame({"k": p["keys"], "v": p["vals"]})
    gb = df.groupby("k")["v"]
    cols = [getattr(gb, f)() for f in p["funcs"]]
    res = pd.concat(cols, axis=1)
    idx = [int(x) for x in res.index.tolist()]
    rows = [[None if pd.isna(x) else float(x) for x in row] for row in res.to_numpy().tolist()]
    return (idx, rows)
