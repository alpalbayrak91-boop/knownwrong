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


def _full_len(p):
    la = p["left"]["a"]
    ra = p["right"]["a"]
    how = p["how"]
    count = 0
    matched_r = set()
    for lk in la:
        hits = [j for j, rk in enumerate(ra) if rk == lk]
        if hits:
            count += len(hits)
            matched_r.update(hits)
        elif how in ("full", "left"):
            count += 1
    if how in ("full", "right"):
        count += len(ra) - len(matched_r)
    return count


def sample(rng: random.Random):
    nl = rng.randint(2, 5)
    nr = rng.randint(2, 5)
    how = rng.choice(["full", "left", "right", "inner"])
    mo = rng.choice(["left_right", "right_left", "left", "right"])
    engine = rng.choice([None, "in-memory", "streaming"])

    la = [rng.randint(0, 4) for _ in range(nl)]
    ra = [rng.randint(0, 4) for _ in range(nr)]

    # Single-side maintain_order ('left' or 'right') does not define secondary tie-breaking
    # on duplicate secondary keys or multiple unmatched secondary rows.
    if mo == "left":
        non_la = [k for k in range(0, 6) if k not in set(la)]
        extra = [rng.choice(non_la)] if non_la else []
        pool = list(dict.fromkeys(la)) + extra
        rng.shuffle(pool)
        ra = pool[: min(nr, len(pool))]
        if len(ra) < 2 and non_la:
            ra = list(dict.fromkeys(la)) + non_la[:1]
    elif mo == "right":
        non_ra = [k for k in range(0, 6) if k not in set(ra)]
        extra = [rng.choice(non_ra)] if non_ra else []
        pool = list(dict.fromkeys(ra)) + extra
        rng.shuffle(pool)
        la = pool[: min(nl, len(pool))]
        if len(la) < 2 and non_ra:
            la = list(dict.fromkeys(ra)) + non_ra[:1]

    # On Polars 1.43.2, streaming engine still orders >= 2 unmatched opposite-side rows by hash partition.
    if engine == "streaming":
        if how in ("full", "left") and mo == "right_left":
            rset = set(ra)
            unm = [i for i, k in enumerate(la) if k not in rset]
            for i in unm[1:]:
                la[i] = rng.choice(ra)
        if how in ("full", "right") and mo == "left_right":
            lset = set(la)
            unm = [j for j, k in enumerate(ra) if k not in lset]
            for j in unm[1:]:
                ra[j] = rng.choice(la)

    lv = [10 * (i + 1) for i in range(len(la))]
    rj = [100 + j for j in range(len(ra))]

    op = rng.choice(["head", "tail", "slice"])
    offset = 0
    if op == "slice":
        offset = rng.randint(-4, 3)
    n = rng.randint(1, max(2, len(la) + len(ra) + 1))
    opt_none = rng.random() < 0.15

    p = {
        "left": {"a": la, "v": lv},
        "right": {"a": ra, "jx": rj},
        "how": how,
        "maintain_order": mo,
        "op": op,
        "n": n,
        "engine": engine,
        "opt_none": opt_none,
    }
    if op == "slice":
        p["offset"] = offset
    return p


def applies(p):
    if p.get("opt_none"):
        return False
    how = p["how"]
    mo = p.get("maintain_order", "left_right")
    if mo not in ("left", "right", "left_right", "right_left"):
        return False
    total = _full_len(p)
    op = p.get("op", "head")
    n = p["n"]
    if op in ("head", "tail"):
        kept = min(total, max(0, n))
    else:
        start, end = _slice_bounds(total, p.get("offset", 0), n)
        kept = end - start
    if not (0 < kept < total):
        return False

    eng = p.get("engine") or "in-memory"
    if how == "left":
        return mo in ("right", "right_left")
    if how == "right":
        return mo in ("left", "left_right")
    if how == "inner":
        return eng == "in-memory"
    if how == "full":
        return True
    return False


def workaround(p):
    import polars as pl
    left = pl.LazyFrame(p["left"])
    right = pl.LazyFrame(p["right"])
    q = left.join(
        right, on="a", how=p["how"], maintain_order=p.get("maintain_order", "left_right")
    )
    op = p.get("op", "head")
    if op == "head":
        q = q.head(p["n"])
    elif op == "tail":
        q = q.tail(p["n"])
    else:
        q = q.slice(p.get("offset", 0), p["n"])
    kw = {"optimizations": pl.QueryOptFlags(slice_pushdown=False)}
    if p.get("engine") is not None:
        kw["engine"] = p["engine"]
    df = q.collect(**kw)
    return [df["v"].to_list(), df["jx"].to_list()]
