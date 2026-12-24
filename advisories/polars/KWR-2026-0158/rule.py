"""Condition and workaround for KWR-2026-0158."""

import math


def sample(rng):
    n = rng.choice([0, 1, 2, 4, 6, 8, 10])
    w = rng.choice([1, 2, 3, 4])
    ms = rng.choice([1, min(2, w), w])
    op = rng.choice(["mean", "sum"])
    dtype = rng.choice(["f64", "f32"])
    has_null = rng.random() < 0.55
    special_kind = rng.choice(["none", "nan", "inf", "ninf", "mixed"])
    vals = [float(rng.randint(-5, 10)) for _ in range(n)]
    if n > 0 and has_null:
        for _ in range(rng.randint(1, min(2, n))):
            vals[rng.randrange(n)] = None
    if n > 0 and special_kind != "none":
        pool = {
            "nan": [float("nan")],
            "inf": [float("inf")],
            "ninf": [float("-inf")],
            "mixed": [float("nan"), float("inf"), float("-inf")],
        }[special_kind]
        for _ in range(rng.randint(1, min(2, n))):
            vals[rng.randrange(n)] = rng.choice(pool)
    return {"values": vals, "window": w, "min_samples": ms, "op": op, "dtype": dtype}


def _finite(v):
    return v is not None and math.isfinite(v)


def _nonfinite(v):
    return v is not None and not math.isfinite(v)


def applies(p):
    vals = p["values"]
    w = p["window"]
    ms = p["min_samples"]
    n = len(vals)
    if n < 2 or w < 2:
        return False
    has_null = any(v is None for v in vals)
    if not any(_nonfinite(v) for v in vals):
        return False

    poisoned_err = False
    dirty_after_nonfinite = False
    corrupted_sum = False
    for i in range(n):
        start = max(0, i - w + 1)
        win = vals[start:i + 1]
        non_null = [v for v in win if v is not None]
        has_nf = any(_nonfinite(v) for v in non_null)
        has_nan = any(math.isnan(v) for v in non_null)
        has_pos = any(v == float("inf") for v in non_null)
        has_neg = any(v == float("-inf") for v in non_null)
        pure_inf = (has_pos ^ has_neg) and not has_nan

        if i == 0:
            continue
        prev_start = max(0, (i - 1) - w + 1)
        leaving = vals[prev_start] if start > prev_start else None
        entering = vals[i]
        prev_win = vals[prev_start:i]
        prev_non_null = [v for v in prev_win if v is not None]
        prev_has_nf = any(_nonfinite(v) for v in prev_non_null)
        recomputed = _nonfinite(leaving) or (has_null and not prev_non_null and leaving is None)

        if recomputed:
            corrupted_sum = False
            if not has_null:
                seen_nf = False
                finite_after = 0
                for v in win:
                    if not math.isfinite(v):
                        seen_nf = True
                    elif seen_nf:
                        finite_after += 1
                poisoned_err = finite_after >= 1
                if finite_after >= 2:
                    corrupted_sum = True
                    if pure_inf and len(non_null) >= ms:
                        return True
            else:
                dirty_after_nonfinite = poisoned_err
            continue

        moves = int(_finite(leaving)) + int(_finite(entering))
        if corrupted_sum:
            if (pure_inf or not has_nf) and len(non_null) >= ms:
                return True
        if prev_has_nf and (not has_null or prev_non_null):
            if (poisoned_err and moves >= 1) or moves >= 2:
                corrupted_sum = True
                if pure_inf and len(non_null) >= ms:
                    return True
            if moves >= 1:
                poisoned_err = True
        elif has_null and dirty_after_nonfinite and moves >= 1 and not has_nf:
            corrupted_sum = True
            if len(non_null) >= ms:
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
