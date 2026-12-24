import random


def sample(rng: random.Random):
    n_groups = rng.randint(1, 3)
    g, t, x = [], [], []
    for gid in range(1, n_groups + 1):
        size = rng.choice([1, 2, 3, 4])
        ts = list(range(1, size + 1))
        if rng.random() < 0.65:
            rng.shuffle(ts)
        xs = rng.sample(range(1, 50), size)
        g.extend([gid] * size)
        t.extend(ts)
        x.extend(xs)
    return {
        "op": rng.choice(["cum_sum", "shift", "diff", "rank", "sum"]),
        "g": g,
        "t": t,
        "x": x,
        "sorted": rng.choice([True, False]),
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
