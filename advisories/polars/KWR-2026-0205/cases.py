"""polars.Series.clip and Expr.clip skip a scalar bound where the opposite Series bound is null."""


def cases():
    return [
        ("scalar lower, Series upper null, val < lower", True,
         {"values": [0, 5, 8], "lower": 2, "upper": [None, 6, 7], "api": "Series", "dtype": "i64"}),
        ("scalar upper, Series lower null, val > upper", True,
         {"values": [8, 5, 2], "lower": [None, 1, 3], "upper": 6, "api": "Series", "dtype": "i64"}),
        ("Expr scalar lower, Series upper null", True,
         {"values": [1, 5], "lower": 3, "upper": [None, 6], "api": "Expr", "dtype": "i64"}),
        ("Expr scalar upper, Series lower null, float64", True,
         {"values": [9.5, 4.0], "lower": [None, 1.0], "upper": 6.0, "api": "Expr", "dtype": "f64"}),
        ("scalar lower, Series upper without nulls", False,
         {"values": [0, 5, 8], "lower": 2, "upper": [4, 6, 7], "api": "Series", "dtype": "i64"}),
        ("scalar lower, Series upper null but val >= lower", False,
         {"values": [3, 5], "lower": 2, "upper": [None, 6], "api": "Series", "dtype": "i64"}),
        ("both bounds Series with nulls", False,
         {"values": [0, 8, 5], "lower": [2, None, 1], "upper": [None, 6, 7], "api": "Series", "dtype": "i64"}),
    ]


def observed(p):
    import polars as pl

    dt = pl.Float64 if p["dtype"] == "f64" else pl.Int64
    s = pl.Series("a", p["values"], dtype=dt)
    lo = p["lower"]
    hi = p["upper"]
    if p["api"] == "Series":
        lo_arg = lo if not isinstance(lo, list) else pl.Series("lo", lo, dtype=dt)
        hi_arg = hi if not isinstance(hi, list) else pl.Series("hi", hi, dtype=dt)
        return s.clip(lower_bound=lo_arg, upper_bound=hi_arg).to_list()
    cols = {"a": s}
    if isinstance(lo, list):
        cols["lo"] = pl.Series("lo", lo, dtype=dt)
        lo_expr = pl.col("lo")
    else:
        lo_expr = lo
    if isinstance(hi, list):
        cols["hi"] = pl.Series("hi", hi, dtype=dt)
        hi_expr = pl.col("hi")
    else:
        hi_expr = hi
    return pl.DataFrame(cols).select(pl.col("a").clip(lower_bound=lo_expr, upper_bound=hi_expr))["a"].to_list()


def expected(p):
    def at(bound, i):
        if bound is None:
            return None
        if isinstance(bound, list):
            return bound[i]
        return bound

    out = []
    for i, v in enumerate(p["values"]):
        if v is None:
            out.append(None)
            continue
        lo, hi = at(p["lower"], i), at(p["upper"], i)
        if lo is not None and v < lo:
            v = lo
        if hi is not None and v > hi:
            v = hi
        out.append(float(v) if p["dtype"] == "f64" else v)
    return out
