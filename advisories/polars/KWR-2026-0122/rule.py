import random


def sample(rng: random.Random):
    mode = rng.choice(["join_where", "join_where", "cross_filter", "eager"])
    pred = rng.choice(["len", "lt_len", "nunique", "eq", "lt"])
    if pred in ("len", "lt_len"):
        na = rng.randint(1, 4)
        nb = rng.randint(1, 4)
        if na == 1 and nb == 1:
            a, b = [1], [1]
        else:
            total = na * nb
            # Include values equal to total and smaller values (so batch-local len differs).
            a = [rng.choice([1, 2, total, total + 1]) for _ in range(na)]
            b = [rng.randint(0, 5) for _ in range(nb)]
    elif pred == "nunique":
        na = rng.randint(2, 4)
        nb = rng.randint(2, 4)
        a = list(range(1, na + 1))
        b = [rng.randint(1, 4) for _ in range(nb)]
    else:
        a = [rng.randint(0, 5) for _ in range(rng.randint(1, 4))]
        b = [rng.randint(0, 5) for _ in range(rng.randint(1, 4))]

    engine = "in-memory" if mode == "eager" else rng.choice(["in-memory", "in-memory", "streaming"])
    mo = None
    if mode == "cross_filter" and rng.random() < 0.35:
        mo = rng.choice(["left", "right", "left_right"])
    return {
        "a": a,
        "b": b,
        "pred": pred,
        "mode": mode,
        "engine": engine,
        "maintain_order": mo,
    }


def applies(p):
    if p["pred"] not in ("len", "lt_len", "nunique"):
        return False
    if p.get("engine") == "streaming":
        return False
    if p.get("mode") == "cross_filter" and p.get("maintain_order") is not None:
        return False
    na, nb = len(p["a"]), len(p["b"])
    if na * nb <= 1:
        return False
    if p["pred"] == "len":
        n = na * nb
        # Needs some value equal to either full len or a smaller batch len.
        return any(0 < v <= n for v in p["a"])
    if p["pred"] == "lt_len":
        n = na * nb
        return any(0 < v < n for v in p["a"])
    # nunique: with >= 2 distinct values in a, splitting batches reduces n_unique.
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
    elif pred == "eq":
        cond = pl.col("a") == pl.col("b")
    else:
        cond = pl.col("a") < pl.col("b")

    left = pl.LazyFrame({"a": p["a"]})
    right = pl.LazyFrame({"b": p["b"]})
    out = left.join_where(right, cond).collect(engine="streaming")
    return sorted([int(a), int(b)] for a, b in zip(out["a"].to_list(), out["b"].to_list()))
