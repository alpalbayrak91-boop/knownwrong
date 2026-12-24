"""Condition and workaround for KWR-2026-0072."""


def sample(rng):
    n = rng.choice([0, 1, 2, 3, 5, 10])
    has_nulls = rng.random() < 0.3
    a = [None if (has_nulls and rng.random() < 0.25) else rng.randint(-5, 5) for _ in range(n)]
    if rng.random() < 0.25:
        b = list(a)
    else:
        b = [None if (has_nulls and rng.random() < 0.25) else rng.randint(-5, 5) for _ in range(n)]
    same_fn = rng.choice([False, False, True])
    mode = rng.choice(["vertical", "collect_all"]) if same_fn else rng.choice(["horizontal", "vertical", "collect_all"])
    same_src = rng.choice([True, True, False])
    cse = rng.choice([True, True, False])
    return {"a": a, "b": b, "mode": mode, "same_src": same_src, "same_fn": same_fn, "cse": cse}


def applies(p):
    if not (p["same_src"] and p["cse"] and not p["same_fn"]):
        return False
    if p["mode"] == "vertical":
        return p["a"] != p["b"]
    # horizontal and collect_all produce distinct column names 'x' vs 'y', so always differ
    return True


def workaround(p):
    import polars as pl
    p2 = dict(p, cse=False)
    s1 = pl.LazyFrame({"a": pl.Series("a", p2["a"], dtype=pl.Int64), "b": pl.Series("b", p2["b"], dtype=pl.Int64)})
    s2 = s1 if p2["same_src"] else pl.LazyFrame({"a": pl.Series("a", p2["a"], dtype=pl.Int64), "b": pl.Series("b", p2["b"], dtype=pl.Int64)})
    opts = pl.QueryOptFlags(comm_subplan_elim=False)
    mode = p2["mode"]

    if p2["same_fn"]:
        def fn(df):
            return df.select(pl.col("a").alias("x"))
        lf1 = s1.map_batches(fn, schema=pl.Schema({"x": pl.Int64}))
        lf2 = s2.map_batches(fn, schema=pl.Schema({"x": pl.Int64}))
        if mode == "vertical":
            return pl.concat([lf1, lf2], how="vertical").collect(optimizations=opts)["x"].to_list()
        r1, r2 = pl.collect_all([lf1, lf2], optimizations=opts)
        return (r1["x"].to_list(), r2["x"].to_list())

    if mode == "vertical":
        lf1 = s1.map_batches(lambda df: df.select(pl.col("a").alias("x")), schema=pl.Schema({"x": pl.Int64}))
        lf2 = s2.map_batches(lambda df: df.select(pl.col("b").alias("x")), schema=pl.Schema({"x": pl.Int64}))
        return pl.concat([lf1, lf2], how="vertical").collect(optimizations=opts)["x"].to_list()

    lf1 = s1.map_batches(lambda df: df.select(pl.col("a").alias("x")), schema=pl.Schema({"x": pl.Int64}))
    lf2 = s2.map_batches(lambda df: df.select(pl.col("b").alias("y")), schema=pl.Schema({"y": pl.Int64}))
    if mode == "collect_all":
        r1, r2 = pl.collect_all([lf1, lf2], optimizations=opts)
        return (list(r1.columns), r1.to_series().to_list(), list(r2.columns), r2.to_series().to_list())
    r = pl.concat([lf1, lf2], how="horizontal").collect(optimizations=opts)
    return (list(r.columns), {c: r[c].to_list() for c in r.columns})
