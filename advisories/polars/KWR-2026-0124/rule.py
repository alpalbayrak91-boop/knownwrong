"""Condition and workaround for KWR-2026-0124."""


def sample(rng):
    pool = ["a", "b", "c", "d", ""]
    n_rows = rng.choice([0, 1, 2, 3, 4, 5, 6])
    rows = [None if rng.random() < 0.12 else rng.choice(pool) for _ in range(n_rows)]
    hit_a = rng.sample(pool, rng.choice([0, 1, 1, 2, 2]))
    hit_b = list(hit_a) if rng.random() < 0.15 else rng.sample(pool, rng.choice([0, 1, 1, 2, 2]))
    len_a = max(len(hit_a), rng.choice([5, 999, 1000, 1000, 1001, 1020, 1200]))
    len_b = max(len(hit_b), rng.choice([5, 999, 1000, 1000, 1001, 1020, 1200]))
    cse = rng.random() < 0.85
    same_src = rng.random() < 0.85
    return {
        "rows": rows,
        "hit_a": hit_a,
        "hit_b": hit_b,
        "len_a": len_a,
        "len_b": len_b,
        "cse": cse,
        "same_src": same_src,
    }


def applies(p):
    if not (p["cse"] and p["same_src"]):
        return False
    if p["len_a"] < 1000 or p["len_b"] < 1000:
        return False
    rows = p["rows"]
    sa, sb = set(p["hit_a"]), set(p["hit_b"])
    first = [x for x in rows if x in sa]
    second = [x for x in rows if x in sb]
    return first != second


def workaround(p):
    import polars as pl
    pad_a = max(0, p["len_a"] - len(p["hit_a"]))
    pad_b = max(0, p["len_b"] - len(p["hit_b"]))
    a = list(p["hit_a"]) + [f"pa_{i}" for i in range(pad_a)]
    b = list(p["hit_b"]) + [f"pb_{i}" for i in range(pad_b)]
    s1 = pl.LazyFrame({"x": pl.Series("x", p["rows"], dtype=pl.String)})
    s2 = s1 if p["same_src"] else pl.LazyFrame({"x": pl.Series("x", p["rows"], dtype=pl.String)})
    lf1 = s1.filter(pl.col("x").is_in(a))
    lf2 = s2.filter(pl.col("x").is_in(b))
    opts = pl.QueryOptFlags(comm_subplan_elim=False)
    return pl.concat([lf1, lf2]).collect(optimizations=opts)["x"].to_list()
