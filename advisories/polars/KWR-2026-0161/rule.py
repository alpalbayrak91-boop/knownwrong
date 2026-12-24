import random


def sample(rng: random.Random):
    n_rows = rng.randint(0, 7)
    rows = [rng.randint(1, 5) for _ in range(n_rows)]
    distinct = len(set(rows))
    op = rng.choice(["unique", "unique", "unique", "group_by_first"])
    keep = rng.choice(["first", "last", "any", "none"]) if op == "unique" else "first"
    tail_op = rng.choice(["tail", "tail", "slice"])
    if tail_op == "slice":
        offset = rng.choice([-distinct - 4, -distinct - 2, -distinct - 1, -max(1, distinct), -max(1, distinct - 1)])
        n = rng.choice([0, max(1, distinct), distinct + 1, distinct + 3, 10])
        mo = True
    else:
        offset = None
        n = rng.choice([0, max(1, distinct), distinct + 1, distinct + 3, 10])
        mo = True if (0 < n < distinct) else rng.choice([True, False])
    p = {
        "rows": rows,
        "n": n,
        "tail_op": tail_op,
        "op": op,
        "keep": keep,
        "maintain_order": mo,
        "engine": rng.choice(["in-memory", "in-memory", "streaming"]),
        "parquet": rng.random() < 0.2,
    }
    if offset is not None:
        p["offset"] = offset
    return p


def applies(p):
    if p.get("engine", "in-memory") == "streaming":
        return False
    op = p.get("op", "unique")
    if op == "unique":
        keep = p.get("keep", "any")
        if keep == "none":
            return False
        if keep == "last" and p.get("maintain_order", True):
            return False
    distinct = len(set(p["rows"]))
    if distinct == 0:
        return False
    n = p["n"]
    if p.get("tail_op", "tail") == "slice":
        off = p["offset"]
        return off < -distinct and n > distinct and (distinct + off + n) > 0
    return n > distinct


def workaround(p):
    import io

    import polars as pl

    rows = p["rows"]
    s = pl.Series("x", rows, dtype=pl.Int64) if not rows else pl.Series("x", rows)
    df = pl.DataFrame({"x": s})
    if p.get("parquet"):
        buf = io.BytesIO()
        df.write_parquet(buf)
        buf.seek(0)
        lf = pl.scan_parquet(buf)
    else:
        lf = df.lazy()

    op = p.get("op", "unique")
    mo = p.get("maintain_order", True)
    if op == "unique":
        q = lf.unique(keep=p.get("keep", "any"), maintain_order=mo)
    else:
        q = lf.group_by("x", maintain_order=mo).first()

    if p.get("tail_op", "tail") == "slice":
        q = q.slice(p["offset"], p["n"])
    else:
        q = q.tail(p["n"])

    out = q.collect(engine=p.get("engine", "in-memory"), slice_pushdown=False)
    return sorted(int(v) for v in out["x"].to_list())
