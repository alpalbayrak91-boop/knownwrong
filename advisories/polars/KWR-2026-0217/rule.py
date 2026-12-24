import random


def _slice_polars(vals, offset, length):
    n = len(vals)
    start = n + offset if offset < 0 else offset
    end = start + length
    start = max(0, start)
    end = min(n, end)
    if end <= start:
        return []
    return vals[start:end]


def sample(rng: random.Random):
    layout = rng.choice(["empty", "one_row", "one_row", "one_row", "two_same", "two_diff", "three_same", "five_mixed"])
    if layout == "empty":
        keys, values = [], []
    elif layout == "one_row":
        keys = [rng.choice([0, 1, -5, 123])]
        values = [None if rng.random() < 0.15 else rng.choice([-1000, -7, 0, 1, 50, 456, 1000])]
    elif layout == "two_same":
        keys = [1, 1]
        values = [None if rng.random() < 0.2 else rng.randint(-50, 50) for _ in range(2)]
    elif layout == "two_diff":
        keys = [1, 2]
        values = [None if rng.random() < 0.2 else rng.randint(-50, 50) for _ in range(2)]
    elif layout == "three_same":
        keys = [1, 1, 1]
        values = [None if rng.random() < 0.2 else rng.randint(-50, 50) for _ in range(3)]
    else:
        keys = [rng.choice([1, 2]) for _ in range(5)]
        values = [None if rng.random() < 0.2 else rng.randint(-50, 50) for _ in range(5)]
    mode = rng.choice(["slice", "filter"])
    return {
        "ctx": rng.choice(["group_by", "over"]),
        "mode": mode,
        "op": rng.choice(["first", "last", "min", "max", "mean", "median", "sum"]),
        "keys": keys,
        "values": values,
        "offset": rng.choice([-2, -1, 0, 1, 2, 5]),
        "length": rng.choice([0, 1, 2, 5]),
        "threshold": rng.choice([-2000, -7, 0, 10, 100, 1000, 2000]),
    }


def applies(p):
    if len(p["values"]) != 1 or p["values"][0] is None or p["op"] == "sum":
        return False
    if p["mode"] == "slice":
        sub = _slice_polars(p["values"], p["offset"], p["length"])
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
