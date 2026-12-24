import random


def sample(rng: random.Random):
    shape_kind = rng.choice(["1x1", "1xN", "Nx1", "MxN", "MxN"])
    if shape_kind == "1x1":
        na, nb = 1, 1
    elif shape_kind == "1xN":
        na, nb = 1, rng.randint(2, 6)
    elif shape_kind == "Nx1":
        na, nb = rng.randint(2, 6), 1
    else:
        na, nb = rng.randint(2, 6), rng.randint(2, 6)

    pred = rng.choice(["len", "lt_len", "nunique", "max", "eq", "lt"])
    total = na * nb
    if pred in ("len", "lt_len"):
        pool = sorted({0, 1, 2, na, nb, total, total + 1})
        a = [rng.choice(pool) for _ in range(na)]
    elif pred in ("nunique", "max"):
        a = [rng.randint(1, max(4, na + 2)) for _ in range(na)]
    else:
        a = [rng.randint(0, 8) for _ in range(na)]
    b = [rng.randint(0, 8) for _ in range(nb)]

    mode = rng.choice(["join_where", "cross_filter", "eager"])
    engine = "in-memory" if mode == "eager" else rng.choice(["in-memory", "in-memory", "streaming"])

    p = {
        "a": a,
        "b": b,
        "pred": pred,
        "mode": mode,
        "engine": engine,
    }
    if mode == "cross_filter":
        mo = rng.choice([None, "none", "left", "right", "left_right", "right_left"])
        if mo is not None:
            p["maintain_order"] = mo
    return p


def applies(p):
    if p["pred"] not in ("len", "lt_len", "nunique", "max"):
        return False
    if p.get("engine") == "streaming":
        return False
    if p.get("mode") == "cross_filter" and p.get("maintain_order") not in (None, "none"):
        return False
    na, nb = len(p["a"]), len(p["b"])
    if na * nb <= 1:
        return False
    if p["pred"] == "len":
        n = na * nb
        return any(0 < v <= n for v in p["a"])
    if p["pred"] == "lt_len":
        n = na * nb
        return any(0 < v < n for v in p["a"])
    return len(set(p["a"])) >= 2


def workaround(p):
    import polars as pl

    pred = p["pred"]
    if pred == "len":
        cond = pl.col("a") == pl.len()
    elif pred == "lt_len":
        cond = pl.col("a") < pl.len()
    elif pred == "nunique":
        cond = pl.col("a") == pl.col("a").n_unique()
    elif pred == "max":
        cond = pl.col("a") == pl.col("a").max()
    elif pred == "eq":
        cond = pl.col("a") == pl.col("b")
    else:
        cond = pl.col("a") < pl.col("b")

    left = pl.LazyFrame({"a": p["a"]})
    right = pl.LazyFrame({"b": p["b"]})
    out = left.join(right, how="cross", maintain_order="left").filter(cond).collect()
    return sorted([int(a), int(b)] for a, b in zip(out["a"].to_list(), out["b"].to_list()))
