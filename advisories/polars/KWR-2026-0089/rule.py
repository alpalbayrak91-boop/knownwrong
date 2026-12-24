import random


def sample(rng: random.Random):
    kind = rng.choice(["struct", "int"])
    n = rng.randint(2, 5)
    if kind == "int":
        rows = [rng.choice([0, 1, 2, 3, 4, 5, 6, 7, 8, 9]) for _ in range(n)]
    else:
        rows = [rng.choice(["", "alpha", "beta", "gamma", "delta", "eps", "zeta"]) for _ in range(n)]
    return {
        "kind": kind,
        "rows": rows,
        "direct": rng.random() < 0.25,
    }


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

    if p["kind"] == "int":
        if p["direct"]:
            vals = [None if v == 0 else [v] for v in p["rows"]]
            out = pl.DataFrame({"d": vals})
        else:
            df = pl.DataFrame({"d": p["rows"]})
            out = df.select(
                pl.when(pl.col("d") == 0).then(pl.lit(None)).otherwise(pl.concat_list([pl.col("d")])).alias("d")
            )
    else:
        if p["direct"]:
            vals = [None if v == "" else [{"locale": "en", "translation": v}] for v in p["rows"]]
            out = pl.DataFrame({"d": vals})
        else:
            df = pl.DataFrame({"d": p["rows"]})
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
    sentinel = 0 if p["kind"] == "int" else ""
    return [val for val, src in zip(values, p["rows"]) if src != sentinel]
