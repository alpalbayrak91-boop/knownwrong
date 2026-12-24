"""Condition and workaround for KWR-2026-0158."""

import math


def sample(rng):
    n = rng.choice([0, 1, 2, 4, 6, 8, 10, 12])
    w = rng.choice([1, 2, 3, 4, 5])
    ms = rng.choice([1, min(2, w), w])
    op = rng.choice(["mean", "sum"])
    dtype = rng.choice(["f64", "f32"])
    has_null = rng.random() < 0.55
    special_kind = rng.choice(["none", "nan", "inf", "ninf", "mixed", "multi_inf"])
    vals = [float(rng.choice([-10, -5, -1, 0, 1, 2, 5, 10])) for _ in range(n)]
    if n > 0 and has_null:
        for _ in range(rng.randint(1, min(3, n))):
            vals[rng.randrange(n)] = None
    if n > 0 and special_kind != "none":
        pool = {
            "nan": [float("nan")],
            "inf": [float("inf")],
            "ninf": [float("-inf")],
            "mixed": [float("nan"), float("inf"), float("-inf")],
            "multi_inf": [float("inf"), float("-inf")],
        }[special_kind]
        count = rng.randint(2, min(4, n)) if special_kind == "multi_inf" and n >= 2 else rng.randint(1, min(2, n))
        for _ in range(count):
            vals[rng.randrange(n)] = rng.choice(pool)
    return {"values": vals, "window": w, "min_samples": ms, "op": op, "dtype": dtype}


def _nonfinite(v):
    return v is not None and not math.isfinite(v)


def applies(p):
    vals = p["values"]
    w = p["window"]
    ms = p["min_samples"]
    n = len(vals)
    if n < 2 or w < 2:
        return False
    first_nf = next((i for i, v in enumerate(vals) if _nonfinite(v)), None)
    if first_nf is None:
        return False
    # Any output window after the first non-finite whose true value is not NaN
    # (either finite or single-sign infinite) is exposed to the poisoned accumulator.
    for i in range(first_nf + 1, n):
        win = [v for v in vals[max(0, i - w + 1): i + 1] if v is not None]
        if len(win) < ms:
            continue
        has_nan = any(math.isnan(v) for v in win)
        has_pos = any(v == float("inf") for v in win)
        has_neg = any(v == float("-inf") for v in win)
        if not has_nan and not (has_pos and has_neg):
            return True
    return False


def workaround(p):
    import polars as pl
    dtype = pl.Float32 if p.get("dtype") == "f32" else pl.Float64
    s = pl.Series("v", p["values"], dtype=dtype)
    if len(s) == 0:
        return []
    w = p["window"]
    ms = p["min_samples"]
    df = s.to_frame().with_row_index("i").rolling("i", period=f"{w}i").agg(
        pl.col("v").drop_nulls().alias("w")
    )
    agg = pl.col("w").list.sum() if p.get("op", "mean") == "sum" else pl.col("w").list.mean()
    out = df.select(
        pl.when(pl.col("w").list.len() >= ms).then(agg).otherwise(None).alias("out")
    )["out"]
    return [None if v is None else float(v) for v in out.to_list()]
