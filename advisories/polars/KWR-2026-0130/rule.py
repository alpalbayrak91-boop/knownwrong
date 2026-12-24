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


def _join_count(p):
    la = p["left"]
    ra = p["right"]
    how = p.get("how", "inner")
    count = 0
    matched_r = set()
    for lk in la:
        hits = [j for j, rk in enumerate(ra) if rk == lk]
        if hits:
            count += len(hits)
            matched_r.update(hits)
        elif how in ("left", "full"):
            count += 1
    if how in ("right", "full"):
        count += len(ra) - len(matched_r)
    return count


def sample(rng: random.Random):
    n_left = rng.randint(2, 6)
    n_right = rng.randint(2, 6)
    left = [rng.randint(0, 4) for _ in range(n_left)]
    right = [rng.randint(0, 4) for _ in range(n_right)]

    how = rng.choice(["inner", "left", "right", "full"])
    maintain_order = rng.choice(["left", "right", "left_right", "right_left"])
    engine = rng.choice(["in-memory", "in-memory", "streaming"])

    # Single-side maintain_order ('left' or 'right') does not define secondary tie-breaking
    # on duplicate secondary keys or multiple unmatched secondary rows.
    if maintain_order == "left":
        non_la = [k for k in range(0, 7) if k not in set(left)]
        extra = [rng.choice(non_la)] if non_la else []
        pool = list(dict.fromkeys(left)) + extra
        rng.shuffle(pool)
        right = pool[: min(n_right, len(pool))]
        if len(right) < 2 and non_la:
            right = list(dict.fromkeys(left)) + non_la[:1]
    elif maintain_order == "right":
        non_ra = [k for k in range(0, 7) if k not in set(right)]
        extra = [rng.choice(non_ra)] if non_ra else []
        pool = list(dict.fromkeys(right)) + extra
        rng.shuffle(pool)
        left = pool[: min(n_left, len(pool))]
        if len(left) < 2 and non_ra:
            left = list(dict.fromkeys(right)) + non_ra[:1]

    # Streaming join orders >= 2 unmatched opposite-side rows across partitions non-deterministically.
    if engine == "streaming":
        if how in ("full", "left") and maintain_order == "right_left":
            rset = set(right)
            unm = [i for i, k in enumerate(left) if k not in rset]
            for i in unm[1:]:
                left[i] = rng.choice(right)
        if how in ("full", "right") and maintain_order == "left_right":
            lset = set(left)
            unm = [j for j, k in enumerate(right) if k not in lset]
            for j in unm[1:]:
                right[j] = rng.choice(left)

    w = [rng.randint(-5, 25) for _ in range(len(right))]

    slice_op = rng.choice(["head", "tail", "slice", "full"])
    if slice_op in ("head", "tail"):
        sl = [slice_op, rng.randint(1, len(left) + 2)]
    elif slice_op == "slice":
        sl = ["slice", rng.randint(-4, 3), rng.randint(1, 4)]
    else:
        sl = ["head", len(left) * len(right) + 5]

    then = rng.choice(["sort", "sum", "min", "unique", "group_by", "count", "none"])
    return {
        "left": left,
        "right": right,
        "w": w,
        "how": how,
        "maintain_order": maintain_order,
        "slice": sl,
        "then": then,
        "engine": engine,
    }


def applies(p):
    if p["then"] in ("none", "count"):
        return False
    how = p.get("how", "inner")
    mo = p["maintain_order"]
    eng = p.get("engine", "in-memory")
    if eng == "in-memory" and how == "left" and mo in ("left", "left_right"):
        return False
    if eng == "in-memory" and how == "right" and mo in ("right", "right_left"):
        return False

    total = _join_count(p)
    how_s, *args = p["slice"]
    if how_s in ("head", "tail"):
        kept = min(total, max(0, args[0]))
    else:
        start, end = _slice_bounds(total, args[0], args[1])
        kept = end - start
    return 0 < kept < total


def workaround(p):
    import polars as pl

    left = pl.LazyFrame({"k": p["left"]})
    right = pl.LazyFrame({"k": p["right"], "w": p["w"]})
    q = left.join(right, on="k", how=p.get("how", "inner"), maintain_order=p["maintain_order"])
    how_s, *args = p["slice"]
    if how_s == "slice":
        q = q.slice(args[0], args[1])
    else:
        q = getattr(q, how_s)(args[0])
    then = p["then"]
    if then == "sort":
        q = q.sort("w")
    elif then == "sum":
        q = q.select(pl.col("w").sum())
    elif then == "min":
        q = q.select(pl.col("w").min())
    elif then == "unique":
        q = q.unique()
    elif then == "group_by":
        q = q.group_by("k").agg(pl.col("w").sum())
    elif then == "count":
        q = q.select(pl.len().alias("w"))
    eng = p.get("engine", "in-memory")
    opts = pl.QueryOptFlags(slice_pushdown=False, check_order_observe=False)
    df = q.collect(optimizations=opts) if eng is None else q.collect(engine=eng, optimizations=opts)
    out = [None if v is None else int(v) for v in df["w"].to_list()]
    return sorted(out, key=lambda v: (0, 0) if v is None else (1, v)) if then in ("unique", "group_by") else out
