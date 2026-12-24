import random


def sample(rng: random.Random):
    n = rng.choice([1, 2, 3, 4, 5, 6])
    n_groups = rng.randint(1, min(3, n))
    palette = ["a", "b", "c"][:n_groups]
    groups = [rng.choice(palette) for _ in range(n)]
    source = rng.choice(["lit", "lit", "first", "sum", "col"])
    dtype = rng.choice(["Int64", "Int32", "UInt64", "Float64", "Float32"])
    op = rng.choice(["cum_sum", "cum_prod", "cum_min", "cum_max", "cum_count", "rank", "ewm_mean", "none"])
    over = rng.random() < 0.8
    if dtype in ("Float64", "Float32"):
        value = float(rng.choice([0.0, 1.5, 2.5, 3.5, -4.5, 7.5]))
        values = [float(rng.choice([0.0, 1.5, 2.5, 3.5, -4.5, 7.5, 9.5])) for _ in range(n)]
    elif dtype == "UInt64":
        value = rng.choice([0, 2, 3, 5, 7, 11])
        values = [rng.choice([0, 2, 3, 5, 7, 11, 13]) for _ in range(n)]
    else:
        value = rng.choice([0, 2, 3, 5, 7, -4, 11])
        values = [rng.choice([0, 2, 3, 5, 7, -4, 11, 13]) for _ in range(n)]
    return {
        "groups": groups,
        "source": source,
        "op": op,
        "value": value,
        "values": values,
        "dtype": dtype,
        "over": over,
    }


def applies(p):
    if not p.get("over", True):
        return False
    if p["source"] not in ("lit", "first", "sum"):
        return False
    if p["op"] == "none":
        return False
    return len(p["groups"]) >= 2


def workaround(p):
    import polars as pl

    dtype = getattr(pl, p.get("dtype", "Int64"))
    data = {"group": p["groups"]}
    if p.get("values") is not None:
        data["x"] = pl.Series("x", p["values"], dtype=dtype)
    df = pl.DataFrame(data)
    op = p.get("op", "cum_sum")

    def apply_op(expr):
        if op == "none":
            return expr
        if op == "ewm_mean":
            return expr.ewm_mean(alpha=0.5)
        return getattr(expr, op)()

    source = p.get("source", "lit")
    if source == "lit":
        expr = apply_op(pl.lit(p["value"], dtype=dtype))
        return df.with_columns(expr.alias("out"))["out"].to_list()

    if source in ("first", "sum"):
        inner = pl.col("x").first() if source == "first" else pl.col("x").sum()
        expr = apply_op(inner)
        if not p.get("over", True):
            return df.with_columns(expr.alias("out"))["out"].to_list()
        agg = df.group_by("group", maintain_order=True).agg(expr.alias("out"))
        return df.select("group").join(agg, on="group", how="left")["out"].to_list()

    expr = apply_op(pl.col("x"))
    if p.get("over", True):
        expr = expr.over("group")
    return df.with_columns(expr.alias("out"))["out"].to_list()
