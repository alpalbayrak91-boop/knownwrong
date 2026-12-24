import random


def sample(rng: random.Random):
    layout = rng.choice(["cross", "cross", "head", "head", "direct", "literal"])
    dtype = rng.choice(["str", "str", "binary", "binary", "int"])
    method = rng.choice([
        "set_intersection", "set_intersection",
        "set_symmetric_difference", "set_symmetric_difference",
        "set_union", "set_difference",
    ])
    pool = ["s1", "s2", "s3", "s4", "s5"] if dtype != "int" else [1, 2, 3, 4, 5]

    def rand_list():
        k = rng.randint(0, 4)
        if rng.random() < 0.3:
            return [rng.choice(pool) for _ in range(k)]
        return rng.sample(pool, k)

    left = rand_list()
    right = rand_list()
    p = {"layout": layout, "dtype": dtype, "method": method, "left": left, "right": right}
    if layout == "head":
        p["extra"] = rand_list()
    return p


def applies(p):
    if p["dtype"] not in ("str", "binary"):
        return False
    if p["layout"] not in ("cross", "head"):
        return False
    if p["method"] not in ("set_intersection", "set_symmetric_difference"):
        return False
    left, right = set(p["left"]), set(p["right"])
    extra = set(p["left"]) if p["layout"] == "cross" else set(p["extra"])
    leaked = extra - right
    if p["method"] == "set_intersection":
        return bool(left & leaked)
    return bool(leaked)


def workaround(p):
    import polars as pl

    def _cast(vals, dtype):
        if dtype == "binary":
            return [v.encode("utf-8") if isinstance(v, str) else v for v in vals]
        return list(vals)

    left = _cast(p["left"], p["dtype"])
    right = _cast(p["right"], p["dtype"])
    inner = {"str": pl.String, "binary": pl.Binary, "int": pl.Int64}[p["dtype"]]
    ltype = pl.List(inner)
    fn = getattr(pl.col("sequence_set").list, p["method"])

    if p["layout"] == "direct":
        pairs = pl.DataFrame(
            {"sequence_set": [left, left], "sequence_set_2": [right, right]},
            schema={"sequence_set": ltype, "sequence_set_2": ltype},
        )
        res = pairs.with_columns(fn(pl.col("sequence_set_2")).alias("out"))["out"][0].to_list()
    elif p["layout"] == "literal":
        df = pl.DataFrame({"sequence_set": [left]}, schema={"sequence_set": ltype})
        res = df.with_columns(fn(right).alias("out"))["out"][0].to_list()
    elif p["layout"] == "head":
        extra = _cast(p.get("extra", left), p["dtype"])
        df = pl.DataFrame(
            {"sequence_set": [left, left], "sequence_set_2": [right, extra]},
            schema={"sequence_set": ltype, "sequence_set_2": ltype},
        )
        rhs = pl.DataFrame({"sequence_set_2": df["sequence_set_2"].head(1).to_list()}, schema={"sequence_set_2": ltype})
        res = pl.DataFrame({"sequence_set": [left]}, schema={"sequence_set": ltype}).with_columns(
            fn(rhs["sequence_set_2"]).alias("out")
        )["out"][0].to_list()
    else:
        df = pl.DataFrame(
            {"filename": ["file_a", "file_b"], "sequence_set": [left, right]},
            schema={"filename": pl.String, "sequence_set": ltype},
        )
        pairs = df.join(df, how="cross", suffix="_2").filter(
            pl.col("filename") < pl.col("filename_2")
        )
        pairs = pl.DataFrame(pairs.to_dict(as_series=False), schema=pairs.schema)
        res = pairs.with_columns(fn(pl.col("sequence_set_2")).alias("out"))["out"][0].to_list()

    if p["dtype"] == "binary":
        res = [x.decode("utf-8") if isinstance(x, bytes) else x for x in res]
    return res
