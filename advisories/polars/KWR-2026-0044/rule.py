import random


def sample(rng: random.Random):
    ctx = rng.choice(["over", "group_by"])
    transform = rng.choice(["cum_sum", "cum_max", "cum_min", "shift", "diff", "sort", "plain"])
    n = rng.choice([0, 1, 2, 3, 4, 5, 6, 8])

    g_mode = rng.choice(["one", "two", "three", "interleaved", "neg", "singleton"])
    if n == 0:
        g = []
    elif g_mode == "one":
        g = [1] * n
    elif g_mode == "two":
        g = [1 if i < n // 2 else 2 for i in range(n)]
    elif g_mode == "three":
        g = [rng.choice([1, 2, 3]) for _ in range(n)]
    elif g_mode == "interleaved":
        g = [i % 2 for i in range(n)]
    elif g_mode == "neg":
        g = [rng.choice([-1, 0, 10]) for _ in range(n)]
    else:
        g = list(range(n))

    x_mode = rng.choice(["with_null", "no_null", "all_null", "lead_null", "tail_null", "mid_null", "dups"])
    vals = [-10, -1, 0, 1, 2, 3, 100]
    if n == 0:
        x = []
    elif x_mode == "all_null":
        x = [None] * n
    elif x_mode == "no_null":
        x = [rng.choice(vals) for _ in range(n)]
    elif x_mode == "lead_null":
        x = [None] + [rng.choice(vals) for _ in range(n - 1)]
    elif x_mode == "tail_null":
        x = [rng.choice(vals) for _ in range(n - 1)] + [None]
    elif x_mode == "mid_null" and n >= 3:
        x = [rng.choice(vals) for _ in range(n)]
        x[rng.randint(1, n - 2)] = None
    elif x_mode == "dups":
        x = [rng.choice([None, 1, 1]) for _ in range(n)]
    else:
        x = [None if rng.random() < 0.35 else rng.choice(vals) for _ in range(n)]

    return {"ctx": ctx, "transform": transform, "g": g, "x": x}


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
    elif t == "cum_min":
        e = e.cum_min()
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
