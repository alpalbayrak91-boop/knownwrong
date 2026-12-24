import random


def sample(rng: random.Random):
    n_groups = rng.randint(1, 3)
    g, x = [], []
    has_null_bias = rng.random() < 0.5
    for gid in range(1, n_groups + 1):
        size = rng.randint(1, 4)
        for _ in range(size):
            g.append(gid)
            if has_null_bias and rng.random() < 0.35:
                x.append(None)
            else:
                x.append(rng.randint(-5, 10))
    return {
        "ctx": rng.choice(["over", "group_by"]),
        "transform": rng.choice(["cum_sum", "cum_max", "shift", "diff", "plain", "sort"]),
        "g": g,
        "x": x,
    }


def applies(p):
    t = p["transform"]
    if t in ("plain", "sort"):
        return False
    if t in ("shift", "diff"):
        return len(p["x"]) > 0
    return None in p["x"]


def workaround(p):
    import polars as pl

    df = pl.DataFrame({"g": p["g"], "x": pl.Series(p["x"], dtype=pl.Int64)})
    e = pl.col("x")
    t = p["transform"]
    if t == "cum_sum":
        e = e.cum_sum()
    elif t == "cum_max":
        e = e.cum_max()
    elif t == "shift":
        e = e.shift(1)
    elif t == "diff":
        e = e.diff()
    elif t == "sort":
        e = e.sort()
    expr = e.drop_nulls().count().alias("c")
    if p["ctx"] == "over":
        out = df.select(expr.over("g"))
    else:
        out = df.group_by("g", maintain_order=True).agg(expr)
    return [int(v) for v in out["c"].to_list()]
