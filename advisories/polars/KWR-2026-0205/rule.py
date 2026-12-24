import random


def sample(rng: random.Random):
    api = rng.choice(["Series", "Expr"])
    dtype = rng.choice(["i64", "f64"])
    mode = rng.choice(["scalar_lo", "scalar_hi", "both_series", "both_scalar"])
    n = rng.randint(1, 5)

    def val():
        if rng.random() < 0.15:
            return None
        x = rng.randint(-5, 15)
        return float(x) if dtype == "f64" else x

    values = [val() for _ in range(n)]
    lo_scalar = float(rng.randint(0, 6)) if dtype == "f64" else rng.randint(0, 6)
    hi_scalar = float(rng.randint(6, 12)) if dtype == "f64" else rng.randint(6, 12)

    def series_bound(lo_end, hi_end):
        out = []
        for _ in range(n):
            if rng.random() < 0.4:
                out.append(None)
            else:
                x = rng.randint(lo_end, hi_end)
                out.append(float(x) if dtype == "f64" else x)
        return out

    if mode == "scalar_lo":
        lower = lo_scalar
        upper = series_bound(int(lo_scalar), 12)
    elif mode == "scalar_hi":
        lower = series_bound(0, int(hi_scalar))
        upper = hi_scalar
    elif mode == "both_series":
        lower = series_bound(0, 5)
        upper = series_bound(6, 12)
    else:
        lower = lo_scalar
        upper = hi_scalar

    return {"values": values, "lower": lower, "upper": upper, "api": api, "dtype": dtype}


def applies(p):
    if len(p["values"]) < 2:
        return False
    lo, hi = p["lower"], p["upper"]
    if not isinstance(lo, list) and isinstance(hi, list) and lo is not None:
        return any(
            v is not None and hi[i] is None and v < lo
            for i, v in enumerate(p["values"])
        )
    if isinstance(lo, list) and not isinstance(hi, list) and hi is not None:
        return any(
            v is not None and lo[i] is None and v > hi
            for i, v in enumerate(p["values"])
        )
    return False


def workaround(p):
    import polars as pl

    dt = pl.Float64 if p["dtype"] == "f64" else pl.Int64
    s = pl.Series("a", p["values"], dtype=dt)
    lo = p["lower"]
    hi = p["upper"]
    if p["api"] == "Series":
        lo_arg = lo if not isinstance(lo, list) else pl.Series("lo", lo, dtype=dt)
        hi_arg = hi if not isinstance(hi, list) else pl.Series("hi", hi, dtype=dt)
        return s.clip(lower_bound=lo_arg).clip(upper_bound=hi_arg).to_list()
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
    return (
        pl.DataFrame(cols)
        .select(pl.col("a").clip(lower_bound=lo_expr).clip(upper_bound=hi_expr))["a"]
        .to_list()
    )
