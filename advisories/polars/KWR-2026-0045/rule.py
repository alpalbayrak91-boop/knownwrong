import random


def sample(rng: random.Random):
    dtype = rng.choice(["UInt8", "UInt16", "UInt32", "UInt64", "UInt32", "UInt8", "Int8", "Int16", "Int32", "Int64"])
    op = rng.choice(["*", "*", "//", "%", "+"])
    k = rng.choice([-3, -2, -1, -2, 1, 2])
    engine = rng.choice(["streaming", "streaming", "streaming", "in-memory", "auto"])
    maintain_order = rng.choice([False, False, False, True])
    typed_lit = rng.choice([False, False, False, False, True])
    n = rng.choice([0, 1, 2, 3])
    vals = [rng.randint(1, 10) for _ in range(n)]
    if n >= 2 and rng.random() < 0.25:
        vals[rng.randrange(n)] = None
    return {
        "u": vals,
        "k": k,
        "op": op,
        "dtype": dtype,
        "engine": engine,
        "maintain_order": maintain_order,
        "typed_lit": typed_lit,
    }


def applies(p):
    return (
        p["engine"] == "streaming"
        and (not p["maintain_order"] or len(p["u"]) == 0)
        and not p["typed_lit"]
        and p["dtype"].startswith("UInt")
        and p["op"] in ("*", "//", "%")
        and p["k"] < 0
    )


def workaround(p):
    import polars as pl

    dt_map = {
        "UInt8": pl.UInt8, "UInt16": pl.UInt16, "UInt32": pl.UInt32, "UInt64": pl.UInt64,
        "Int8": pl.Int8, "Int16": pl.Int16, "Int32": pl.Int32, "Int64": pl.Int64,
    }
    dt = dt_map[p["dtype"]]
    rhs = pl.lit(p["k"], dtype=pl.Int64) if p.get("typed_lit") else p["k"]
    col = pl.col("u")
    expr = {
        "*": col * rhs,
        "//": col // rhs,
        "%": col % rhs,
        "+": col + rhs,
        "-": col - rhs,
    }[p["op"]]
    n = len(p["u"])
    lf = (
        pl.DataFrame({
            "s": pl.Series([f"r{i}" for i in range(n)], dtype=pl.String),
            "u": pl.Series(p["u"], dtype=dt),
        })
        .lazy()
        .with_columns(expr.alias("x"))
        .unique(subset=["s", "u", "x"], maintain_order=p["maintain_order"])
    )
    df = lf.collect(engine="in-memory").sort("s")
    return {"dtype": str(df.schema["x"]), "values": [None if v is None else int(v) for v in df["x"].to_list()]}
