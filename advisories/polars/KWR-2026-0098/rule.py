import random


def sample(rng: random.Random):
    how = rng.choice(["inner", "full"])
    order = rng.choice(["left", "left_right", "right_left", "none"])
    engine = rng.choice(["in-memory", "in-memory", "streaming"])
    use_filter = rng.random() < 0.3
    aligned = rng.random() < 0.3

    if order == "right_left":
        left_a = [1, 0, 2, 0, 1]
        right_a = [0, 1, 2]
        n = 5
        mode = rng.choice(["partial", "full", "none", "past_end"])
        if mode == "partial":
            offset, length = 1, rng.choice([2, 3])
        elif mode == "full":
            offset, length = 0, n
        elif mode == "past_end":
            offset, length = n + 2, 1
        else:
            offset, length = None, None
        return {
            "left": {"a": left_a, "s": ["k"] * len(left_a)},
            "right": {"a": right_a},
            "how": how,
            "order": order,
            "engine": engine,
            "offset": offset,
            "length": length,
            "filter": use_filter,
        }

    # For left / left_right / none: 2 or 3 distinct keys, reversed when misaligned.
    n = rng.choice([2, 3])
    if aligned:
        left_a = list(range(n))
        right_a = list(range(n))
    else:
        left_a = list(reversed(range(n)))
        right_a = list(range(n))
    if order == "none":
        mode = rng.choice(["full", "none", "past_end"])
    else:
        mode = rng.choice(["partial", "partial", "full", "none", "past_end"])
    if mode == "partial":
        offset = rng.randrange(0, n)
        length = rng.randint(1, n - 1)
    elif mode == "full":
        offset, length = 0, n
    elif mode == "past_end":
        offset, length = n + 2, 1
    else:
        offset, length = None, None
    return {
        "left": {"a": left_a, "s": ["k"] * n},
        "right": {"a": right_a},
        "how": how,
        "order": order,
        "engine": engine,
        "offset": offset,
        "length": length,
        "filter": use_filter if how == "inner" else False,
    }


def applies(p):
    order = p["order"]
    if order == "none":
        return False
    engine = p.get("engine", "in-memory")
    how = p.get("how", "inner")
    if engine != "in-memory" and not (how == "full" and order == "right_left"):
        return False
    off, ln = p["offset"], p["length"]
    if off is None or ln is None or ln <= 0:
        return False
    left_a = p["left"]["a"]
    right_a = p["right"]["a"]
    n = len(left_a)
    if off >= n or (off == 0 and ln >= n):
        return False
    if order in ("left", "left_right"):
        if left_a == right_a:
            return False
    elif order in ("right", "right_left"):
        if len(left_a) == len(right_a):
            return False
    return True


def workaround(p):
    import polars as pl
    lf1 = pl.LazyFrame(p["left"])
    lf2 = pl.LazyFrame(p["right"])
    q = lf1.join(lf2, on="a", how=p.get("how", "inner"), maintain_order=p["order"])
    if p.get("filter"):
        q = q.filter(pl.col("s") == "k")
    if p["offset"] is not None:
        q = q.slice(p["offset"], p["length"])
    df = q.collect(engine=p.get("engine", "in-memory"), optimizations=pl.QueryOptFlags.none())
    out = [None if v is None else int(v) for v in df["a"].to_list()]
    return sorted(out) if p["order"] == "none" else out
