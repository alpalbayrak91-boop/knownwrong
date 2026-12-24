import random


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
    if how == "full":
        count += len(ra) - len(matched_r)
    return count


def sample(rng: random.Random):
    la = [rng.choice([0, 1]) for _ in range(4)]
    ra = [rng.choice([0, 1]) for _ in range(3)]
    if rng.random() < 0.3:
        ra.append(5)
    lv = [10 * (i + 1) for i in range(len(la))]
    rj = [9 - j for j in range(len(ra))]
    how = rng.choice(["full", "full", "left", "inner"])
    mo = rng.choice(["left_right", "right_left", "left", "right"])
    n = rng.choice([1, 2, 3, 4, 10])
    engine = rng.choice([None, "in-memory", "streaming"])
    opt_none = rng.random() < 0.15
    return {
        "left": {"a": la, "v": lv},
        "right": {"a": ra, "jx": rj},
        "how": how,
        "maintain_order": mo,
        "n": n,
        "engine": engine,
        "opt_none": opt_none,
    }


def applies(p):
    if p.get("opt_none"):
        return False
    how = p["how"]
    mo = p.get("maintain_order", "left_right")
    n = p["n"]
    total = _full_len(p)
    if not (0 < n < total):
        return False
    return how in ("full", "left", "inner") and mo in ("left", "right", "left_right", "right_left")


def workaround(p):
    import polars as pl
    left = pl.LazyFrame(p["left"])
    right = pl.LazyFrame(p["right"])
    q = left.join(
        right, on="a", how=p["how"], maintain_order=p.get("maintain_order", "left_right")
    ).head(p["n"])
    df = q.collect(optimizations=pl.QueryOptFlags.none())
    return [df["v"].to_list(), df["jx"].to_list()]
