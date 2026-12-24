import random

MIN_I128 = -(1 << 127)
MAX_I128 = (1 << 127) - 1
MAX_U128 = (1 << 128) - 1
ROUND_CUTOFF = MIN_I128 - (1 << 74)


def sample(rng: random.Random):
    api = rng.choice(["series", "dataframe", "from_dicts"])
    dtype_choices = ["Int128", "Int128", None, None, "UInt128"] if api == "from_dicts" else ["Int128", "Int128", None, None, "UInt128", "Int64"]
    dtype = rng.choice(dtype_choices)
    pool = [
        None,
        0,
        1,
        5,
        -1,
        MIN_I128,
        MIN_I128 - 1,
        MIN_I128 - 2,
        MIN_I128 - (1 << 63),
        ROUND_CUTOFF + 1,
        ROUND_CUTOFF,
        ROUND_CUTOFF - 1,
        MIN_I128 - (1 << 75),
        -(1 << 128),
        MAX_I128,
        MAX_I128 + 1,
        MAX_U128 + 1,
    ]
    n = rng.randint(1, 4)
    values = [rng.choice(pool) for _ in range(n)]
    if dtype is None:
        inferred_pool = [None, 0, 1, 5, -1, MIN_I128 - 1, ROUND_CUTOFF - 1, -(1 << 128), MAX_U128 + 1]
        values = [rng.choice(inferred_pool) for _ in range(n)]
    return {"api": api, "dtype": dtype, "values": values}


def applies(p):
    dtype, values = p["dtype"], p["values"]
    if dtype == "Int128":
        return any(v is not None and ROUND_CUTOFF <= v < MIN_I128 for v in values)
    if dtype is None:
        return any(v is not None and (v < MIN_I128 or v > MAX_U128) for v in values)
    return False


def workaround(p):
    import polars as pl

    dmap = {"Int128": pl.Int128, "UInt128": pl.UInt128, "Int64": pl.Int64, "Float64": pl.Float64}
    api, dtype_name, values = p["api"], p["dtype"], p["values"]
    if dtype_name == "Int128":
        clean = [v if (v is not None and MIN_I128 <= v <= MAX_I128) else None for v in values]
    elif dtype_name is None:
        clean = [v if (v is not None and MIN_I128 <= v <= MAX_U128) else None for v in values]
    else:
        clean = list(values)
    dtype = dmap[dtype_name] if dtype_name is not None else None
    if api == "series":
        s = pl.Series(clean, dtype=dtype, strict=False) if dtype is not None else pl.Series(clean, strict=False)
    elif api == "dataframe":
        s = (
            pl.DataFrame({"a": clean}, schema={"a": dtype}, strict=False)["a"]
            if dtype is not None
            else pl.DataFrame({"a": clean}, strict=False)["a"]
        )
    else:
        rows = [{"a": v} for v in clean]
        s = (
            pl.from_dicts(rows, schema={"a": dtype}, strict=False)["a"]
            if dtype is not None
            else pl.from_dicts(rows, strict=False)["a"]
        )
    return {
        "dtype": str(s.dtype),
        "values": [None if v is None else (int(v) if isinstance(v, int) else float(v)) for v in s.to_list()],
    }
