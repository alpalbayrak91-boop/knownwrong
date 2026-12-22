"""polars resolves the supertype of a very large untyped integer literal (outside the
Int64 and UInt64 ranges) and a typed integer literal to the small dtype, so the
addition overflows to null instead of widening to Int128."""


def cases():
    return [
        ("int8 + 2**70", True, {"small": 1, "dtype": "Int8", "big": 2 ** 70}),
        ("int32 + 2**70", True, {"small": 1, "dtype": "Int32", "big": 2 ** 70}),
        ("int64 + 2**70", True, {"small": 1, "dtype": "Int64", "big": 2 ** 70}),
        ("int8 + (-2**70)", True, {"small": 1, "dtype": "Int8", "big": -(2 ** 70)}),
        # Near misses: the literal fits in Int64/UInt64, so no Int128 widening is needed.
        ("int8 + 1000 fits in int64", False, {"small": 1, "dtype": "Int8", "big": 1000}),
        ("int32 + 2**30 fits in int64", False, {"small": 1, "dtype": "Int32", "big": 2 ** 30}),
        ("int64 + 2**62 fits in int64", False, {"small": 1, "dtype": "Int64", "big": 2 ** 62}),
    ]


def observed(p):
    import polars as pl
    dtype = getattr(pl, p["dtype"])
    one = pl.lit(p["small"], dtype=dtype)
    return pl.select(pl.lit(p["big"]) + one).item()


def expected(p):
    # Plain integer addition: the sum of two integers is exact in Python, and the
    # documented behaviour of polars arithmetic is to widen to a supertype that can
    # hold both operands (Int128 for literals that do not fit in Int64/UInt64).
    return p["big"] + p["small"]
