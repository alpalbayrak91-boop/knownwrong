import random


def sample(rng: random.Random):
    key = rng.choice(["lit_str", "lit_int", "lit_bool", "lit_none", "lit_float", "lit_alias", "lit_expr", "col"])
    agg = rng.choice(["len", "len_plus_1", "col_len", "col_count", "len_and_col_count"])
    n = rng.choice([0, 1, 2, 3, 5, 20])
    engine = rng.choice(["streaming", "streaming", "in-memory", "auto"])
    maintain_order = rng.choice([False, False, True])
    nulls = rng.choice([False, True])
    return {"n": n, "engine": engine, "key": key, "agg": agg, "maintain_order": maintain_order, "nulls": nulls}


def applies(p):
    return (
        p["engine"] == "streaming"
        and not p["maintain_order"]
        and p["key"] != "col"
        and p["agg"] in ("len", "len_plus_1")
        and p["n"] != 1
    )


def workaround(p):
    import polars as pl

    n = p["n"]
    if p.get("nulls"):
        vals = [None if i % 2 == 0 else str(i) for i in range(n)]
    else:
        vals = [str(i) for i in range(n)]
    lf = pl.LazyFrame({"a": pl.Series(vals, dtype=pl.String)})
    key_map = {
        "lit_str": pl.lit("G"),
        "lit_int": pl.lit(1),
        "lit_bool": pl.lit(True),
        "lit_none": pl.lit(None),
        "lit_float": pl.lit(1.5),
        "lit_alias": pl.lit("G").alias("k"),
        "lit_expr": (pl.lit(1) + pl.lit(2)).alias("k"),
        "col": pl.col("a"),
    }
    agg_map = {
        "len": pl.len().alias("val"),
        "len_plus_1": (pl.len() + 1).alias("val"),
        "col_len": pl.col("a").len().alias("val"),
        "col_count": pl.col("a").count().alias("val"),
        "len_and_col_count": pl.len().alias("val"),
    }
    agg_kind = p.get("agg", "len")
    aggs = [agg_map[agg_kind]]
    if agg_kind == "len_and_col_count":
        aggs.append(pl.col("a").count().alias("c"))
    out = lf.group_by(key_map[p.get("key", "lit_str")], maintain_order=p.get("maintain_order", False)).agg(*aggs).collect(engine="in-memory")
    return sorted(int(v) for v in out["val"].to_list())
