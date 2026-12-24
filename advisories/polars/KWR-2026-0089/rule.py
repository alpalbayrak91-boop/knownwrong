import random


def sample(rng: random.Random):
    kind = rng.choice(["struct", "int", "str"])
    direct = rng.random() < 0.25
    n = rng.choice([0, 1, 2, 3, 4, 5, 6])
    sentinel = 0 if kind == "int" else ""
    pool = [-10, -1, 1, 2, 5, 10, 99] if kind == "int" else ["a", "b", "hello", "world", " ", "tr-ş"]

    mode = rng.choice(["random", "none", "all", "first", "middle", "last", "multi", "dups"])
    if n == 0:
        rows = []
    elif mode == "none":
        rows = [rng.choice(pool) for _ in range(n)]
    elif mode == "all":
        rows = [sentinel] * n
    elif mode == "first":
        rows = [sentinel] + [rng.choice(pool) for _ in range(n - 1)]
    elif mode == "last":
        rows = [rng.choice(pool) for _ in range(n - 1)] + [sentinel]
    elif mode == "middle" and n >= 3:
        rows = [rng.choice(pool) for _ in range(n)]
        rows[rng.randint(1, n - 2)] = sentinel
    elif mode == "dups":
        val = rng.choice(pool)
        rows = [sentinel if rng.random() < 0.4 else val for _ in range(n)]
    else:
        rows = [sentinel if rng.random() < 0.35 else rng.choice(pool) for _ in range(n)]

    return {"kind": kind, "rows": rows, "direct": direct}


def applies(p):
    if p["direct"]:
        return False
    sentinel = 0 if p["kind"] == "int" else ""
    seen_null = False
    for v in p["rows"]:
        if v == sentinel:
            seen_null = True
        elif seen_null:
            return True
    return False


def workaround(p):
    import io
    import polars as pl

    kind = p["kind"]
    rows = p["rows"]
    if len(rows) == 0:
        if kind == "int":
            out = pl.DataFrame({"d": pl.Series([], dtype=pl.List(pl.Int64))})
        elif kind == "str":
            out = pl.DataFrame({"d": pl.Series([], dtype=pl.List(pl.String))})
        else:
            out = pl.DataFrame(
                {"d": pl.Series([], dtype=pl.List(pl.Struct({"locale": pl.String, "translation": pl.String})))}
            )
    elif kind == "int":
        if p["direct"]:
            vals = [None if v == 0 else [v] for v in rows]
            out = pl.DataFrame({"d": vals})
        else:
            df = pl.DataFrame({"d": rows})
            out = df.select(
                pl.when(pl.col("d") == 0).then(pl.lit(None)).otherwise(pl.concat_list([pl.col("d")])).alias("d")
            )
    elif kind == "str":
        if p["direct"]:
            vals = [None if v == "" else [v] for v in rows]
            out = pl.DataFrame({"d": vals})
        else:
            df = pl.DataFrame({"d": rows})
            out = df.select(
                pl.when(pl.col("d") == "").then(pl.lit(None)).otherwise(pl.concat_list([pl.col("d")])).alias("d")
            )
    else:
        if p["direct"]:
            vals = [None if v == "" else [{"locale": "en", "translation": v}] for v in rows]
            out = pl.DataFrame({"d": vals})
        else:
            df = pl.DataFrame({"d": rows})
            out = df.select(
                pl.when(pl.col("d") == "")
                .then(pl.lit(None))
                .otherwise(
                    pl.concat_list([pl.struct([pl.lit("en").alias("locale"), pl.col("d").alias("translation")])])
                )
                .alias("d")
            )
    out = out.with_columns(pl.col("d").list.eval(pl.element()))
    buf = io.BytesIO()
    out.write_parquet(buf)
    buf.seek(0)
    values = pl.read_parquet(buf)["d"].to_list()
    sentinel = 0 if kind == "int" else ""
    return [val for val, src in zip(values, rows) if src != sentinel]
