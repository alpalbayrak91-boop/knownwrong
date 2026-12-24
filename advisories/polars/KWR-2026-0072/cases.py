"""polars CSE treats two different map_batches callables on the same LazyFrame as one subplan."""


def cases():
    return [
        ("distinct functions, horizontal concat", True,
         {"a": [1, 2, 3], "b": [4, 5, 6], "mode": "horizontal", "same_src": True, "same_fn": False, "cse": True}),
        ("distinct functions, vertical concat", True,
         {"a": [1, 2, 3], "b": [4, 5, 6], "mode": "vertical", "same_src": True, "same_fn": False, "cse": True}),
        ("distinct functions, collect_all", True,
         {"a": [10, 20], "b": [30, 40], "mode": "collect_all", "same_src": True, "same_fn": False, "cse": True}),
        ("distinct functions, empty horizontal", True,
         {"a": [], "b": [], "mode": "horizontal", "same_src": True, "same_fn": False, "cse": True}),
        ("same function object, vertical concat", False,
         {"a": [1, 2, 3], "b": [4, 5, 6], "mode": "vertical", "same_src": True, "same_fn": True, "cse": True}),
        ("distinct sources, vertical concat", False,
         {"a": [1, 2, 3], "b": [4, 5, 6], "mode": "vertical", "same_src": False, "same_fn": False, "cse": True}),
        ("distinct functions, cse disabled", False,
         {"a": [1, 2, 3], "b": [4, 5, 6], "mode": "horizontal", "same_src": True, "same_fn": False, "cse": False}),
    ]


def observed(p):
    import polars as pl

    s1 = pl.LazyFrame({"a": pl.Series("a", p["a"], dtype=pl.Int64), "b": pl.Series("b", p["b"], dtype=pl.Int64)})
    s2 = s1 if p["same_src"] else pl.LazyFrame({"a": pl.Series("a", p["a"], dtype=pl.Int64), "b": pl.Series("b", p["b"], dtype=pl.Int64)})
    opts = pl.QueryOptFlags(comm_subplan_elim=p["cse"])
    mode = p["mode"]

    if p["same_fn"]:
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


def expected(p):
    a, b = list(p["a"]), list(p["b"])
    mode = p["mode"]
    if p["same_fn"]:
        if mode == "vertical":
            return a + a
        return (a, a)
    if mode == "vertical":
        return a + b
    if mode == "collect_all":
        return (["x"], a, ["y"], b)
    return (["x", "y"], {"x": a, "y": b})
