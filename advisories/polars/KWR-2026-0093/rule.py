"""Rule for KWR-2026-0093: large untyped integer literals with typed integers."""

_I64_MIN = -(2 ** 63)
_U64_MAX = 2 ** 64 - 1


def applies(p):
    big = p["big"]
    dt = p["dtype"]
    if dt == "Int128":
        return False
    if dt == "UInt128":
        return big < _I64_MIN
    return big < _I64_MIN or big > _U64_MAX


def workaround(p):
    import polars as pl

    dtype = getattr(pl, p["dtype"])
    target = pl.UInt128 if (p["dtype"] == "UInt128" and p["big"] >= 0) else pl.Int128
    rhs = pl.lit(p["big"], dtype=target)
    if p.get("as_col"):
        df = pl.DataFrame({"a": pl.Series("a", [p["small"]], dtype=dtype)})
        lhs = pl.col("a").cast(target)
        expr = (rhs + lhs) if p["op"] == "add" else (rhs - lhs) if p["op"] == "sub" else (rhs * lhs)
        return df.select(expr).item()
    lhs = pl.lit(p["small"], dtype=target)
    expr = (rhs + lhs) if p["op"] == "add" else (rhs - lhs) if p["op"] == "sub" else (rhs * lhs)
    return pl.select(expr).item()


def sample(rng):
    dt = rng.choice([
        "Int8", "Int16", "Int32", "Int64", "Int128",
        "UInt8", "UInt16", "UInt32", "UInt64", "UInt128",
    ])
    op = rng.choice(["add", "sub", "mul"])
    as_col = rng.choice([False, True])
    if dt.startswith("UInt"):
        small = rng.randint(1, 5)
    else:
        small = rng.choice([-3, -1, 1, 2, 5])

    bucket = rng.choice([
        "small_pos", "small_neg", "i64_edge", "u64_range",
        "over_u64", "under_i64", "huge_pos", "huge_neg",
    ])
    if bucket == "small_pos":
        big = rng.randint(1, 1000)
    elif bucket == "small_neg":
        big = -rng.randint(1, 1000)
    elif bucket == "i64_edge":
        big = -(2 ** 63) if (op == "add" and small > 0) else 2 ** 60
    elif bucket == "u64_range":
        if op == "mul":
            big = rng.randint(1, 10 ** 8)
        elif dt.startswith("UInt"):
            big = 2 ** 63 + rng.randint(0, 1000)
        else:
            big = rng.choice([2 ** 63, 2 ** 64 - 1])
    elif bucket == "over_u64":
        big = 2 ** 64 + rng.randint(0, 100)
    elif bucket == "under_i64":
        big = -(2 ** 63) - 1 - rng.randint(0, 100)
    elif bucket == "huge_pos":
        big = 2 ** rng.randint(65, 100) + rng.randint(0, 1000)
    else:
        big = -(2 ** rng.randint(65, 100)) - rng.randint(0, 1000)

    return {"small": small, "dtype": dt, "big": big, "op": op, "as_col": as_col}
