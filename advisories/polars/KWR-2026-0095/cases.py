"""polars.Series(dtype=pl.Int128, strict=False) keeps some out-of-range values as the Int128 minimum instead of null."""

MIN_I128 = -(1 << 127)
MAX_I128 = (1 << 127) - 1


def cases():
    return [
        ("min - 1", True, {"values": [MIN_I128 - 1]}),
        ("min - 2", True, {"values": [MIN_I128 - 2]}),
        ("min - 2**63", True, {"values": [MIN_I128 - (1 << 63)]}),
        ("mixed in-range and min - 1", True, {"values": [0, MIN_I128 - 1, 5]}),
        ("exactly min", False, {"values": [MIN_I128]}),
        ("exactly max", False, {"values": [MAX_I128]}),
        ("in-range negatives", False, {"values": [MIN_I128 + 1, -1, 0]}),
        ("far out of range, -2**128", False, {"values": [-(1 << 128)]}),
    ]


def observed(p):
    import polars as pl
    s = pl.Series(p["values"], dtype=pl.Int128, strict=False)
    return [None if v is None else int(v) for v in s.to_list()]


def expected(p):
    # With strict=False, values that cannot be represented in the target dtype become null.
    # Int128 holds exactly the integers in [-2**127, 2**127 - 1].
    return [v if MIN_I128 <= v <= MAX_I128 else None for v in p["values"]]
