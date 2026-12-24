"""Untyped integers outside 64-bit range fail to widen to Int128/UInt128 in arithmetic."""


def cases():
    return [
        ("int8 + 2**64", True, {"small": 1, "dtype": "Int8", "big": 2 ** 64, "op": "add", "as_col": False}),
        ("int32 + 2**70", True, {"small": 1, "dtype": "Int32", "big": 2 ** 70, "op": "add", "as_col": False}),
        ("int64 col + 2**70", True, {"small": 1, "dtype": "Int64", "big": 2 ** 70, "op": "add", "as_col": True}),
        ("uint32 + 2**64", True, {"small": 1, "dtype": "UInt32", "big": 2 ** 64, "op": "add", "as_col": False}),
        ("int8 + (-2**63 - 1)", True, {"small": 1, "dtype": "Int8", "big": -(2 ** 63) - 1, "op": "add", "as_col": False}),
        ("uint128 + (-2**63 - 1)", True, {"small": 1, "dtype": "UInt128", "big": -(2 ** 63) - 1, "op": "add", "as_col": False}),
        ("2**70 - int32(1)", True, {"small": 1, "dtype": "Int32", "big": 2 ** 70, "op": "sub", "as_col": False}),
        # Near misses: fits in Int64/UInt64, already Int128, or non-negative with UInt128.
        ("int8 + 1000 fits in int64", False, {"small": 1, "dtype": "Int8", "big": 1000, "op": "add", "as_col": False}),
        ("int8 + (-2**63) fits in int64", False, {"small": 1, "dtype": "Int8", "big": -(2 ** 63), "op": "add", "as_col": False}),
        ("int8 + (2**64 - 1) fits in uint64", False, {"small": 1, "dtype": "Int8", "big": 2 ** 64 - 1, "op": "add", "as_col": False}),
        ("int128 + 2**70 already int128", False, {"small": 1, "dtype": "Int128", "big": 2 ** 70, "op": "add", "as_col": False}),
        ("uint128 + 2**70 already uint128", False, {"small": 1, "dtype": "UInt128", "big": 2 ** 70, "op": "add", "as_col": False}),
    ]


def observed(p):
    import polars as pl

    dtype = getattr(pl, p["dtype"])
    rhs = pl.lit(p["big"])
    if p.get("as_col"):
        df = pl.DataFrame({"a": pl.Series("a", [p["small"]], dtype=dtype)})
        lhs = pl.col("a")
        expr = (rhs + lhs) if p["op"] == "add" else (rhs - lhs) if p["op"] == "sub" else (rhs * lhs)
        return df.select(expr).item()
    lhs = pl.lit(p["small"], dtype=dtype)
    expr = (rhs + lhs) if p["op"] == "add" else (rhs - lhs) if p["op"] == "sub" else (rhs * lhs)
    return pl.select(expr).item()


_RANGES = {
    "Int8": (8, True), "Int16": (16, True), "Int32": (32, True), "Int64": (64, True), "Int128": (128, True),
    "UInt8": (8, False), "UInt16": (16, False), "UInt32": (32, False), "UInt64": (64, False), "UInt128": (128, False),
}


def _fits(v, bits, signed):
    if signed:
        return -(1 << (bits - 1)) <= v < (1 << (bits - 1))
    return 0 <= v < (1 << bits)


def _wrap(v, bits, signed):
    mod = 1 << bits
    v %= mod
    if signed and v >= (1 << (bits - 1)):
        v -= mod
    return v


def _supertype(dt, big):
    bits, signed = _RANGES[dt]
    if _fits(big, bits, signed):
        return bits, signed
    if signed:
        for b in (8, 16, 32, 64, 128):
            if b >= bits and _fits(big, b, True):
                return b, True
        return 128, True
    if big >= 0:
        for b in (8, 16, 32, 64, 128):
            if b >= bits and _fits(big, b, False):
                return b, False
        return 128, False
    # Unsigned typed + negative untyped literal widens to signed
    # (Polars promotes UInt64 + negative Int64 to Int64, not Int128)
    for b in (16, 32, 64, 128):
        if (b > bits or (bits == 64 and b == 64)) and _fits(big, b, True):
            return b, True
    return 128, True


def expected(p):
    raw = (
        p["big"] + p["small"]
        if p["op"] == "add"
        else p["big"] - p["small"]
        if p["op"] == "sub"
        else p["big"] * p["small"]
    )
    bits, signed = _supertype(p["dtype"], p["big"])
    return _wrap(raw, bits, signed)
