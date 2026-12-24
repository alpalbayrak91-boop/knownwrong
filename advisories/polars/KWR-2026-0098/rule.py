import random


def _slice_bounds(total, offset, length):
    if offset >= 0:
        start = min(total, offset)
        end = min(total, offset + length)
    else:
        raw = total + offset
        if raw < 0:
            start = 0
            end = min(total, max(0, length + raw))
        else:
            start = raw
            end = min(total, raw + length)
    return start, max(start, end)


def _joined_len(p):
    left_a = p["left"]["a"]
    left_s = p["left"]["s"]
    right_a = p["right"]["a"]
    how = p.get("how", "inner")
    use_filter = p.get("filter", False)
    count = 0
    matched_r = set()
    for lval, sval in zip(left_a, left_s):
        hits = [j for j, rval in enumerate(right_a) if rval == lval]
        if hits:
            matched_r.update(hits)
            if not use_filter or sval == "k":
                count += len(hits)
        elif how == "full" and (not use_filter or sval == "k"):
            count += 1
    if how == "full" and not use_filter:
        count += len(right_a) - len(matched_r)
    return count


def sample(rng: random.Random):
    how = rng.choice(["inner", "inner", "full"])
    order = rng.choice(["left", "right", "left_right", "right_left", "none"])
    engine = rng.choice(["in-memory", "in-memory", "streaming"])
    use_filter = (rng.random() < 0.35) if how == "inner" else False

    nl = rng.randint(2, 6)
    nr = rng.randint(2, 5)
    left_a = [rng.randint(0, 4) for _ in range(nl)]
    right_a = [rng.randint(0, 4) for _ in range(nr)]
    if how == "full" and (order == "right" or (engine == "streaming" and order == "right_left")):
        # Single-side order="right" and streaming 1.43.2 do not order >= 2 unmatched left rows by left position
        right_set = set(right_a)
        unmatched = [i for i, k in enumerate(left_a) if k not in right_set]
        for i in unmatched[1:]:
            left_a[i] = rng.choice(right_a)

    left_s = [rng.choice(["k", "k", "m"]) if use_filter else "k" for _ in range(nl)]
    p_base = {"left": {"a": left_a, "s": left_s}, "right": {"a": right_a}, "how": how, "filter": use_filter}
    total = _joined_len(p_base)

    if order == "none":
        mode = rng.choice(["none", "full", "past_end"])
    else:
        mode = rng.choice(["pos", "neg", "full", "none", "past_end"])

    if mode == "none":
        offset, length = None, None
    elif mode == "full":
        offset, length = 0, total + rng.randint(0, 2)
    elif mode == "past_end":
        offset, length = total + rng.randint(1, 3), rng.randint(1, 3)
    elif mode == "neg":
        offset = -rng.randint(1, max(1, total + 1))
        length = rng.randint(1, max(1, total))
    else:
        offset = rng.randint(0, max(0, total - 1))
        length = rng.randint(1, max(1, total))

    return {
        "left": {"a": left_a, "s": left_s},
        "right": {"a": right_a},
        "how": how,
        "order": order,
        "offset": offset,
        "length": length,
        "filter": use_filter,
        "engine": engine,
    }


def applies(p):
    order = p["order"]
    if order == "none":
        return False
    off, ln = p["offset"], p["length"]
    if off is None or ln is None or ln <= 0:
        return False
    total = _joined_len(p)
    start, end = _slice_bounds(total, off, ln)
    kept = end - start
    if not (0 < kept < total):
        return False
    engine = p.get("engine", "in-memory")
    how = p.get("how", "inner")
    if engine == "in-memory":
        return how in ("inner", "full")
    return how == "full"


def workaround(p):
    import polars as pl
    lf1 = pl.LazyFrame(p["left"])
    lf2 = pl.LazyFrame(p["right"])
    q = lf1.join(lf2, on="a", how=p.get("how", "inner"), maintain_order=p["order"])
    if p.get("filter"):
        q = q.filter(pl.col("s") == "k")
    if p["offset"] is not None:
        q = q.slice(p["offset"], p["length"])
    df = q.collect(
        engine=p.get("engine", "in-memory"),
        optimizations=pl.QueryOptFlags(slice_pushdown=False),
    )
    out = [None if v is None else int(v) for v in df["a"].to_list()]
    return sorted(out, key=lambda v: (v is None, 0 if v is None else v)) if p["order"] == "none" else out
