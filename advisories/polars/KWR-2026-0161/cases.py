"""polars#26429: lazy unique()/group_by().tail(n) or negative slice() mis-slices groups when n exceeds group count."""


def cases():
    return [
        ("unique().tail(10) on 5 distinct", True, {"rows": [1, 2, 3, 4, 5], "n": 10, "op": "unique", "keep": "any", "maintain_order": True, "engine": "in-memory"}),
        ("unique(keep='first').tail(4) on 3 distinct", True, {"rows": [7, 7, 8, 9], "n": 4, "op": "unique", "keep": "first", "maintain_order": True, "engine": "in-memory"}),
        ("unique(keep='last', maintain_order=False).tail(10) on 3 distinct", True, {"rows": [1, 1, 2, 2, 3], "n": 10, "op": "unique", "keep": "last", "maintain_order": False, "engine": "in-memory"}),
        ("group_by().first().tail(10) on 5 distinct", True, {"rows": [1, 2, 3, 4, 5], "n": 10, "op": "group_by_first", "maintain_order": True, "engine": "in-memory"}),
        ("unique().slice(-10, 8) on 5 distinct", True, {"rows": [1, 2, 3, 4, 5], "n": 8, "offset": -10, "tail_op": "slice", "op": "unique", "keep": "any", "maintain_order": True, "engine": "in-memory"}),
        # Near misses
        ("unique().tail(5) equals 5 distinct", False, {"rows": [1, 2, 3, 4, 5], "n": 5, "op": "unique", "keep": "any", "maintain_order": True, "engine": "in-memory"}),
        ("unique().tail(10) on streaming engine", False, {"rows": [1, 2, 3, 4, 5], "n": 10, "op": "unique", "keep": "any", "maintain_order": True, "engine": "streaming"}),
        ("unique(keep='none').tail(10) with dups", False, {"rows": [1, 1, 2, 2, 3], "n": 10, "op": "unique", "keep": "none", "maintain_order": True, "engine": "in-memory"}),
        ("unique(keep='last', maintain_order=True).tail(10) with dups", False, {"rows": [1, 1, 2, 2, 3], "n": 10, "op": "unique", "keep": "last", "maintain_order": True, "engine": "in-memory"}),
        ("unique().tail(10) on empty frame", False, {"rows": [], "n": 10, "op": "unique", "keep": "any", "maintain_order": True, "engine": "in-memory"}),
    ]


def observed(p):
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
    elif op == "group_by_first":
        q = lf.group_by("x", maintain_order=mo).first()
    else:
        raise ValueError(op)

    if p.get("tail_op", "tail") == "slice":
        q = q.slice(p["offset"], p["n"])
    else:
        q = q.tail(p["n"])

    out = q.collect(engine=p.get("engine", "in-memory"))
    return sorted(int(v) for v in out["x"].to_list())


def expected(p):
    rows = p["rows"]
    op = p.get("op", "unique")
    keep = p.get("keep", "any")
    if op == "unique" and keep == "none":
        counts = {}
        for v in rows:
            counts[v] = counts.get(v, 0) + 1
        seen = [v for v in rows if counts[v] == 1]
    elif op == "unique" and keep == "last":
        seen = []
        for v in reversed(rows):
            if v not in seen:
                seen.append(v)
        seen.reverse()
    else:
        seen = []
        for v in rows:
            if v not in seen:
                seen.append(v)
    n = p["n"]
    if p.get("tail_op", "tail") == "slice":
        off = p["offset"]
        if off < 0:
            start = len(seen) + off
            end = start + n
            sliced = [] if (end <= 0 or n <= 0) else seen[max(0, start):end]
        else:
            sliced = seen[off:off + n]
    else:
        sliced = seen[-n:] if n > 0 else []
    return sorted(sliced)
