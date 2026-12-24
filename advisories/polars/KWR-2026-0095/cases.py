"""strict=False converts out-of-range Python ints via f64 instead of returning null."""

MIN_I64 = -(1 << 63)
MAX_I64 = (1 << 63) - 1
MAX_U64 = (1 << 64) - 1
MIN_I128 = -(1 << 127)
MAX_I128 = (1 << 127) - 1
MAX_U128 = (1 << 128) - 1
ROUND_CUTOFF = MIN_I128 - (1 << 74)


def cases():
    return [
        ("Series Int128 MIN - 1", True, {"api": "series", "dtype": "Int128", "values": [MIN_I128 - 1]}),
        ("Series Int128 exact f64 tie MIN - 2**74", True, {"api": "series", "dtype": "Int128", "values": [ROUND_CUTOFF]}),
        ("DataFrame Int128 mixed with MIN - 2**63", True, {"api": "dataframe", "dtype": "Int128", "values": [0, MIN_I128 - (1 << 63), None, 5]}),
        ("from_dicts Int128 MIN - 2", True, {"api": "from_dicts", "dtype": "Int128", "values": [0, MIN_I128 - 2]}),
        ("Series inferred dtype [1, 2**128]", True, {"api": "series", "dtype": None, "values": [1, MAX_U128 + 1]}),
        ("DataFrame inferred dtype [1, MIN - 1]", True, {"api": "dataframe", "dtype": None, "values": [1, MIN_I128 - 1]}),
        ("Series String out-of-range int", True, {"api": "series", "dtype": "String", "values": [0, MAX_U128 + 1]}),
        ("DataFrame Boolean out-of-range int", True, {"api": "dataframe", "dtype": "Boolean", "values": [0, MIN_I128 - 1]}),
        ("from_dicts Float64 out-of-range int", True, {"api": "from_dicts", "dtype": "Float64", "values": [0, MIN_I128 - 1]}),
        ("Series Int128 MIN - 2**74 - 1", False, {"api": "series", "dtype": "Int128", "values": [ROUND_CUTOFF - 1]}),
        ("Series Int128 -2**128", False, {"api": "series", "dtype": "Int128", "values": [-(1 << 128)]}),
        ("Series Int128 exact MIN and MAX", False, {"api": "series", "dtype": "Int128", "values": [MIN_I128, MAX_I128]}),
        ("Series Int128 positive overflow 2**128", False, {"api": "series", "dtype": "Int128", "values": [MAX_U128 + 1]}),
        ("Series UInt128 overflow 2**128", False, {"api": "series", "dtype": "UInt128", "values": [MAX_U128 + 1]}),
        ("Series Int64 MIN_I128 - 1", False, {"api": "series", "dtype": "Int64", "values": [MIN_I128 - 1]}),
    ]


def _serialize_val(v):
    if v is None:
        return None
    if isinstance(v, (bool, str)):
        return v
    if isinstance(v, int):
        return int(v)
    return float(v)


def observed(p):
    import polars as pl

    dmap = {
        "Int128": pl.Int128,
        "UInt128": pl.UInt128,
        "Int64": pl.Int64,
        "Float64": pl.Float64,
        "String": pl.String,
        "Boolean": pl.Boolean,
    }
    dtype = dmap[p["dtype"]] if p["dtype"] is not None else None
    api, values = p["api"], p["values"]
    if api == "series":
        s = pl.Series(values, dtype=dtype, strict=False) if dtype is not None else pl.Series(values, strict=False)
    elif api == "dataframe":
        s = (
            pl.DataFrame({"a": values}, schema={"a": dtype}, strict=False)["a"]
            if dtype is not None
            else pl.DataFrame({"a": values}, strict=False)["a"]
        )
    else:
        rows = [{"a": v} for v in values]
        s = (
            pl.from_dicts(rows, schema={"a": dtype}, strict=False)["a"]
            if dtype is not None
            else pl.from_dicts(rows, strict=False)["a"]
        )
    return {
        "dtype": str(s.dtype),
        "values": [_serialize_val(v) for v in s.to_list()],
    }


def expected(p):
    api, dtype, values = p["api"], p["dtype"], p["values"]
    if dtype == "Int128":
        return {"dtype": "Int128", "values": [v if (v is not None and MIN_I128 <= v <= MAX_I128) else None for v in values]}
    if dtype == "UInt128":
        return {"dtype": "UInt128", "values": [v if (v is not None and 0 <= v <= MAX_U128) else None for v in values]}
    if dtype == "Int64":
        return {"dtype": "Int64", "values": [v if (v is not None and MIN_I64 <= v <= MAX_I64) else None for v in values]}
    if dtype == "Float64":
        if api == "from_dicts":
            return {"dtype": "Float64", "values": [float(v) if (v is not None and MIN_I128 <= v <= MAX_U128) else None for v in values]}
        return {"dtype": "Float64", "values": [None if v is None else float(v) for v in values]}
    if dtype == "String":
        return {"dtype": "String", "values": [str(v) if (v is not None and MIN_I128 <= v <= MAX_U128) else None for v in values]}
    if dtype == "Boolean":
        return {"dtype": "Boolean", "values": [bool(v) if (v is not None and MIN_I128 <= v <= MAX_U128) else None for v in values]}

    out = [v if (v is not None and MIN_I128 <= v <= MAX_U128) else None for v in values]
    non_null = [v for v in out if v is not None]
    if not non_null:
        return {"dtype": "Null", "values": out}
    if all(MIN_I64 <= v <= MAX_I64 for v in non_null):
        return {"dtype": "Int64", "values": out}
    if api != "from_dicts" and all(0 <= v <= MAX_U64 for v in non_null) and any(v > MAX_I64 for v in non_null):
        return {"dtype": "UInt64", "values": out}
    if all(v > MAX_I128 for v in non_null):
        return {"dtype": "UInt128", "values": out}
    return {
        "dtype": "Int128",
        "values": [v if (v is not None and MIN_I128 <= v <= MAX_I128) else None for v in out],
    }
