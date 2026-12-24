import random


def sample(rng: random.Random):
    api = rng.choice(["ctx", "df_sql", "lf_sql", "pl_sql"])
    func = rng.choice(["COUNT", "COUNT*", "SUM", "MIN", "MAX"])
    partition = rng.choice([True, False])
    order = rng.choice(["ASC", "DESC", None])
    if not partition and order is None:
        order = rng.choice(["ASC", "DESC"])
    n = rng.randint(1, 6)
    g = [rng.choice(["a", "b", "c"]) for _ in range(n)]
    x = [rng.randint(1, 50) for _ in range(n)]
    # Distinct order keys so ROWS and RANGE semantics agree
    y = rng.sample(range(1, 20), n)
    return {"g": g, "x": x, "y": y, "func": func, "partition": partition, "order": order, "api": api}


def applies(p):
    if p["order"] is None:
        return False
    if not p["partition"]:
        return len(p["x"]) >= 2
    counts = {}
    for k in p["g"]:
        counts[k] = counts.get(k, 0) + 1
    return any(c >= 2 for c in counts.values())


def workaround(p):
    import polars as pl

    df = pl.DataFrame({"g": p["g"], "x": p["x"], "y": p["y"]})
    fn = p["func"]
    desc = p["order"] == "DESC"
    if p["order"] is None:
        expr = pl.len() if fn == "COUNT*" else getattr(pl.col("x"), fn.lower())()
        if p["partition"]:
            expr = expr.over("g")
        return [int(v) for v in df.select(expr.alias("w"))["w"].to_list()]

    if fn == "COUNT*":
        cum = pl.int_range(0, pl.len()) + 1
    elif fn == "COUNT":
        cum = pl.col("x").cum_count()
    elif fn == "SUM":
        cum = pl.col("x").cum_sum()
    elif fn == "MIN":
        cum = pl.col("x").cum_min()
    else:
        cum = pl.col("x").cum_max()

    part = "g" if p["partition"] else pl.lit(1)
    out = df.select(cum.over(part, order_by="y", descending=desc).alias("w"))
    return [int(v) for v in out["w"].to_list()]
