"""Condition and workaround rule for KWR-2026-0226."""


def sample(rng):
    n = rng.choice([0, 1, 2, 3, 4, 5])
    cond = [rng.choice([True, False, False, None]) for _ in range(n)]
    is_struct = rng.choice([True, True, True, False])
    has_null = rng.choice([False, False, True])
    if is_struct:
        s = [
            {
                "x": rng.choice([None, -5, 0, 1, 5]),
                "y": rng.randint(-5, 5),
            }
            for _ in range(n)
        ]
        if has_null and n > 0:
            idx = rng.randrange(n)
            s[idx] = None
            if all(v is None for v in s):
                s[0] = {"x": 1, "y": 2}
    else:
        s = [rng.randint(-5, 5) for _ in range(n)]
        if has_null and n > 0:
            s[rng.randrange(n)] = None
    return {
        "cond": cond,
        "s": s,
        "then_null": rng.choice([True, True, False]),
        "swap": rng.choice([False, False, True]),
        "struct": is_struct,
    }


def applies(p):
    return (
        p["struct"]
        and len(p["cond"]) >= 2
        and p["then_null"]
        and not p["swap"]
        and all(v is not None for v in p["s"])
    )


def workaround(p):
    import polars as pl

    df = pl.DataFrame({
        "cond": pl.Series("cond", p["cond"], dtype=pl.Boolean),
        "s": p["s"],
    })
    if p["swap"]:
        expr = pl.when(pl.col("cond")).then(pl.col("s")).otherwise(None)
    elif p["then_null"]:
        expr = pl.when(~pl.col("cond").fill_null(False)).then(pl.col("s")).otherwise(None)
    else:
        expr = pl.when(pl.col("cond")).then(pl.col("s")).otherwise(pl.col("s"))
    out = df.select(expr.alias("out"))["out"]
    return {
        "is_null": out.is_null().to_list(),
        "values": out.to_list(),
    }
