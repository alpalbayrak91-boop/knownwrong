import random


def sample(rng: random.Random):
    n_rows = rng.randint(0, 7)
    rows = [rng.randint(1, 5) for _ in range(n_rows)]
    distinct = len(set(rows))
    n = rng.choice([0, max(1, distinct), distinct + 1, distinct + 3, 10])
    op = rng.choice(["unique", "unique", "unique", "group_by_first"])
    keep = rng.choice(["first", "last", "any", "none"]) if op == "unique" else "first"
    return {
        "rows": rows,
        "n": n,
        "op": op,
        "keep": keep,
        "maintain_order": rng.choice([True, False]),
        "engine": rng.choice(["in-memory", "in-memory", "streaming"]),
        "parquet": rng.random() < 0.2,
    }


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
    return distinct > 0 and p["n"] > distinct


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
        q = lf.unique(keep=p.get("keep", "any"), maintain_order=mo).tail(p["n"])
    else:
        q = lf.group_by("x", maintain_order=mo).first().tail(p["n"])

    out = q.collect(engine=p.get("engine", "in-memory"), slice_pushdown=False)
    return sorted(int(v) for v in out["x"].to_list())
