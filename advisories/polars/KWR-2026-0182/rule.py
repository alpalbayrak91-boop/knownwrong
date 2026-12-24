"""Condition and workaround for KWR-2026-0182."""

import math


def sample(rng):
    n = rng.choice([0, 1, 2, 4, 5, 6, 8, 10, 12, 16])
    w = rng.randint(max(1, min(3, n)), max(1, n)) if n >= 3 and rng.random() < 0.7 else rng.randint(1, max(1, n))
    ms = rng.choice([1, min(3, w), w])
    q = rng.choice([0.0, 0.25, 0.5, 0.75, 1.0]) if rng.random() < 0.2 else round(rng.uniform(0.05, 0.95), 2)
    # Exclude 'midpoint': Polars 1.32.0 still has a separate unfixed bug in no-null rolling midpoint.
    interp = rng.choice([None, None, "nearest", "nearest", "nearest", "nearest", "linear", "lower", "higher"])
    use_ties = rng.random() < 0.2
    if use_ties:
        vals = [float(rng.choice([0, 1, 2, 5])) for _ in range(n)]
    else:
        vals = [round(rng.uniform(-50.0, 50.0), 2) for _ in range(n)]
    if n >= 2 and rng.random() < 0.3:
        for _ in range(rng.randint(1, min(2, n))):
            vals[rng.randrange(n)] = None
    return {
        "values": vals,
        "q": q,
        "window": w,
        "min_samples": ms,
        "interpolation": interp,
    }


def applies(p):
    interp = p["interpolation"] or "nearest"
    if interp != "nearest":
        return False
    vals = p["values"]
    w = p["window"]
    ms = p["min_samples"]
    q = p["q"]
    for i in range(len(vals)):
        win = sorted(v for v in vals[max(0, i - w + 1): i + 1] if v is not None)
        m = len(win)
        if m < ms or m < 2:
            continue
        old_idx = min(int(math.floor(m * q)), m - 1)
        new_idx = min(int(math.floor((m - 1) * q + 0.5)), m - 1)
        if old_idx != new_idx and win[old_idx] != win[new_idx]:
            return True
    return False


def workaround(p):
    import polars as pl

    s = pl.Series("v", p["values"], dtype=pl.Float64)
    if len(s) == 0:
        return []
    w = p["window"]
    ms = p["min_samples"]
    q = p["q"]
    interp = p["interpolation"] or "nearest"
    df = s.to_frame().with_row_index("i").rolling("i", period=f"{w}i").agg(
        pl.col("v").drop_nulls().alias("w")
    )
    out = df.select(
        pl.when(pl.col("w").list.len() >= ms)
        .then(pl.col("w").list.eval(pl.element().quantile(q, interpolation=interp)).list.first())
        .otherwise(None)
        .alias("out")
    )["out"]
    return [None if v is None else float(v) for v in out.to_list()]
