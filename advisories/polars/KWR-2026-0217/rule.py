import random


def sample(rng: random.Random):
    layout = rng.choice(["one_row", "one_row", "two_same", "two_diff", "three_same"])
    if layout == "one_row":
        keys = [1]
        values = [None if rng.random() < 0.1 else rng.randint(-50, 50)]
    elif layout == "two_same":
        keys = [1, 1]
        values = [rng.randint(-50, 50), rng.randint(-50, 50)]
    elif layout == "two_diff":
        keys = [1, 2]
        values = [rng.randint(-50, 50), rng.randint(-50, 50)]
    else:
        keys = [1, 1, 1]
        values = [rng.randint(-50, 50) for _ in range(3)]
    mode = rng.choice(["slice", "filter"])
    return {
        "ctx": rng.choice(["group_by", "over"]),
        "mode": mode,
        "op": rng.choice(["first", "last", "min", "max", "mean", "median", "sum"]),
        "keys": keys,
        "values": values,
        "offset": rng.choice([0, 1, 2]),
        "length": rng.choice([0, 1, 2]),
        "threshold": rng.choice([-100, 0, 100]),
    }


def applies(p):
    if len(p["values"]) != 1 or p["values"][0] is None or p["op"] == "sum":
        return False
    if p["mode"] == "slice":
        sub = p["values"][p["offset"]:p["offset"] + p["length"]]
    else:
        sub = [v for v in p["values"] if v > p["threshold"]]
    return len(sub) == 0


def workaround(p):
    import polars as pl

    df = pl.DataFrame({
        "key": p["keys"],
        "value": pl.Series(p["values"], dtype=pl.Int64),
    })
    e = pl.col("value")
    if p["mode"] == "slice":
        e = e.slice(p["offset"], p["length"])
    else:
        e = e.filter(pl.col("value") > p["threshold"])
    op = p["op"]
    if p["ctx"] == "over":
        if op == "sum":
            agg_df = df.group_by("key").agg(e.sum().alias("value"))
        else:
            agg_df = (
                df.group_by("key")
                .agg(e.alias("_lst"))
                .with_columns(
                    pl.col("_lst").list.eval(getattr(pl.element(), op)()).list.first().alias("value")
                )
                .select(["key", "value"])
            )
        res = df.select("key").join(agg_df, on="key", how="left")["value"].to_list()
    else:
        if op == "sum":
            res = df.group_by("key").agg(e.sum()).sort("key")["value"].to_list()
        else:
            res = (
                df.group_by("key")
                .agg(e.alias("_lst"))
                .sort("key")
                .select(pl.col("_lst").list.eval(getattr(pl.element(), op)()).list.first().alias("value"))["value"]
                .to_list()
            )
    if op in ("mean", "median"):
        return [None if v is None else float(v) for v in res]
    return [None if v is None else int(v) for v in res]
