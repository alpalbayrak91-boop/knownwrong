"""polars.Series.clip ignores the scalar lower bound on rows where the Series upper bound is null."""


def cases():
    return [
        ("scalar lower, Series upper with null", True,
         {"values": [0, 5, 8], "lower": 2, "upper": [None, 6, 7]}),
        ("scalar lower, Series upper null on low value", True,
         {"values": [1, 5], "lower": 3, "upper": [None, 6]}),
        ("scalar lower, Series upper null on several low values", True,
         {"values": [0, 1, 9], "lower": 4, "upper": [None, None, 8]}),
        ("scalar lower, Series upper without nulls", False,
         {"values": [0, 5, 8], "lower": 2, "upper": [4, 6, 7]}),
        ("scalar lower, Series upper null but value already above lower", False,
         {"values": [3, 5], "lower": 2, "upper": [None, 6]}),
        ("scalar upper, Series lower null but value already below upper", False,
         {"values": [0, 5, 8], "lower": [None, 1, 3], "upper": 4}),
    ]


def observed(p):
    import polars as pl
    s = pl.Series(p["values"])
    lower = p["lower"] if isinstance(p["lower"], int) else pl.Series(p["lower"])
    upper = p["upper"] if isinstance(p["upper"], int) else pl.Series(p["upper"])
    return s.clip(lower_bound=lower, upper_bound=upper).to_list()


def expected(p):
    # Documented rule (accepted issue #27086): "Null in one bound should disable
    # clipping only on that side for that row, while the other non-null bound
    # should continue to apply." Thus each non-null bound clamps independently.
    def at(bound, i):
        return bound if isinstance(bound, int) else bound[i]

    out = []
    for i, v in enumerate(p["values"]):
        lo, hi = at(p["lower"], i), at(p["upper"], i)
        if lo is not None and v < lo:
            v = lo
        if hi is not None and v > hi:
            v = hi
        out.append(v)
    return out
