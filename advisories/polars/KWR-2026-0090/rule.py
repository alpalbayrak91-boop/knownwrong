import random


def sample(rng: random.Random):
    op = rng.choice(["cum_sum", "cum_prod", "shift", "diff", "rank", "sum"])
    sorted_flag = rng.choice([True, False])
    n_groups = rng.choice([0, 1, 2, 3])
    g, t, x = [], [], []
    for gid in range(1, n_groups + 1):
        size = rng.choice([1, 2, 3, 4, 5])
        if rng.random() < 0.2:
            ts = [rng.randint(-3, 3) for _ in range(size)]
        else:
            ts = list(range(1, size + 1))
            if rng.random() < 0.65:
                rng.shuffle(ts)
        val_kind = rng.choice(["distinct", "neg", "zeros", "dups"])
        if val_kind == "distinct":
            xs = rng.sample(range(1, 50), size)
        elif val_kind == "neg":
            xs = [rng.randint(-10, 10) for _ in range(size)]
        elif val_kind == "zeros":
            xs = [rng.choice([0, 1, -2, 3]) for _ in range(size)]
        else:
            pool = [rng.randint(-5, 5) for _ in range(min(2, size))]
            xs = [rng.choice(pool) for _ in range(size)]
        g.extend([gid] * size)
        t.extend(ts)
        x.extend(xs)
    return {
        "op": op,
        "g": g,
        "t": t,
        "x": x,
        "sorted": sorted_flag,
    }


def applies(p):
    if not p["sorted"] or p["op"] == "sum":
        return False
    groups = {}
    for g, t in zip(p["g"], p["t"]):
        groups.setdefault(g, []).append(t)
    return any(ts != sorted(ts) for ts in groups.values())


def workaround(p):
    import polars as pl

    df = pl.DataFrame({"g": p["g"], "t": p["t"], "x": p["x"]})
    if p["sorted"]:
        df = df.set_sorted("g")
    e = pl.col("x")
    op = p["op"]
    if op == "cum_sum":
        e = e.cum_sum()
    elif op == "cum_prod":
        e = e.cum_prod()
    elif op == "shift":
        e = e.shift(1)
    elif op == "diff":
        e = e.diff()
    elif op == "rank":
        e = e.rank()
    elif op == "sum":
        e = e.sum()
    out = (
        df.with_row_index("_i")
        .sort(["g", "t"])
        .with_columns(e.over("g").alias("_res"))
        .sort("_i")["_res"]
        .to_list()
    )
    return [None if v is None else (float(v) if op == "rank" else int(v)) for v in out]
