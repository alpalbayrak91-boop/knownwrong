import random

MIN_I128 = -(1 << 127)
MAX_I128 = (1 << 127) - 1
MAX_U128 = (1 << 128) - 1
ROUND_CUTOFF = MIN_I128 - (1 << 74)


def sample(rng: random.Random):
    api = rng.choice(["series", "dataframe", "from_dicts"])
    if api == "from_dicts":
        dtype_choices = ["Int128", None, "String", "UInt128", "Float64"]
    else:
        dtype_choices = ["Int128", None, "String", "Boolean", "UInt128", "Int64", "Float64"]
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
        MAX_U128,
        MAX_U128 + 1,
    ]
    n = rng.randint(1, 4)
    if api == "from_dicts" and dtype == "String":
        str_pool = [None, 0, 1, 5, -1, MIN_I128 - 1, ROUND_CUTOFF, -(1 << 128), MAX_U128 + 1]
        values = [rng.choice(str_pool) for _ in range(n)]
    elif dtype is None:
        inferred_pool = [
            None, 0, 1, 5, -1,
            (1 << 64), MAX_I128, MAX_U128,
            MIN_I128 - 1, ROUND_CUTOFF - 1, -(1 << 128), MAX_U128 + 1,
        ]
        values = [rng.choice(inferred_pool) for _ in range(n)]
    else:
        values = [rng.choice(pool) for _ in range(n)]
    return {"api": api, "dtype": dtype, "values": values}


def applies(p):
    api, dtype, values = p["api"], p["dtype"], p["values"]
    if dtype == "Int128":
        return any(v is not None and ROUND_CUTOFF <= v < MIN_I128 for v in values)
    if dtype in (None, "String"):
        return any(v is not None and (v < MIN_I128 or v > MAX_U128) for v in values)
    if dtype == "Boolean" and api in ("series", "dataframe"):
        return any(v is not None and (v < MIN_I128 or v > MAX_U128) for v in values)
    if dtype == "Float64" and api == "from_dicts":
        return any(v is not None and (v < MIN_I128 or v > MAX_U128) for v in values)
    return False


def _serialize_val(v):
    if v is None:
        return None
    if isinstance(v, (bool, str)):
        return v
    if isinstance(v, int):
        return int(v)
    return float(v)


def workaround(p):
    import polars as pl

    dmap = {
        "Int128": pl.Int128,
        "UInt128": pl.UInt128,
        "Int64": pl.Int64,
        "Float64": pl.Float64,
        "String": pl.String,
        "Boolean": pl.Boolean,
    }
    api, dtype_name, values = p["api"], p["dtype"], p["values"]
    if dtype_name == "Int128":
        clean = [v if (v is not None and MIN_I128 <= v <= MAX_I128) else None for v in values]
    elif dtype_name in (None, "String", "Boolean") or (dtype_name == "Float64" and api == "from_dicts"):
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
        "values": [_serialize_val(v) for v in s.to_list()],
    }
