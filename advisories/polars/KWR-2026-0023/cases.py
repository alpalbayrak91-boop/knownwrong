"""polars streaming group_by with only input-independent expressions and pl.len() returns 1 for any row count."""


def cases():
    return [
        ("3 rows, lit str key, pl.len(), streaming", True,
         {"n": 3, "engine": "streaming", "key": "lit_str", "agg": "len", "maintain_order": False}),
        ("0 rows, lit str key, pl.len(), streaming", True,
         {"n": 0, "engine": "streaming", "key": "lit_str", "agg": "len", "maintain_order": False}),
        ("5 rows, lit expr key, pl.len() + 1, streaming", True,
         {"n": 5, "engine": "streaming", "key": "lit_expr", "agg": "len_plus_1", "maintain_order": False}),
        ("1 row, lit str key, pl.len(), streaming", False,
         {"n": 1, "engine": "streaming", "key": "lit_str", "agg": "len", "maintain_order": False}),
        ("3 rows, lit str key, pl.len(), in-memory", False,
         {"n": 3, "engine": "in-memory", "key": "lit_str", "agg": "len", "maintain_order": False}),
        ("3 rows, lit str key, pl.len(), maintain_order=True", False,
         {"n": 3, "engine": "streaming", "key": "lit_str", "agg": "len", "maintain_order": True}),
        ("3 rows, lit str key, pl.col('a').len(), streaming", False,
         {"n": 3, "engine": "streaming", "key": "lit_str", "agg": "col_len", "maintain_order": False}),
        ("3 rows, column key, pl.len(), streaming", False,
         {"n": 3, "engine": "streaming", "key": "col", "agg": "len", "maintain_order": False}),
    ]


def _run(p, engine, maintain_order=None, agg=None):
    import polars as pl

    n = p["n"]
    if p.get("nulls"):
        vals = [None if i % 2 == 0 else str(i) for i in range(n)]
    else:
        vals = [str(i) for i in range(n)]
    lf = pl.LazyFrame({"a": pl.Series(vals, dtype=pl.String)})
    key_kind = p.get("key", "lit_str")
    key_map = {
        "lit_str": pl.lit("G"),
        "lit_int": pl.lit(1),
        "lit_bool": pl.lit(True),
        "lit_none": pl.lit(None),
        "lit_float": pl.lit(1.5),
        "lit_alias": pl.lit("G").alias("k"),
        "lit_expr": (pl.lit(1) + pl.lit(2)).alias("k"),
        "col": pl.col("a"),
    }
    agg_kind = agg if agg is not None else p.get("agg", "len")
    agg_map = {
        "len": pl.len().alias("val"),
        "len_plus_1": (pl.len() + 1).alias("val"),
        "col_len": pl.col("a").len().alias("val"),
        "col_count": pl.col("a").count().alias("val"),
        "len_and_col_count": pl.len().alias("val"),
    }
    mo = maintain_order if maintain_order is not None else p.get("maintain_order", False)
    aggs = [agg_map[agg_kind]]
    if agg_kind == "len_and_col_count":
        aggs.append(pl.col("a").count().alias("c"))
    out = lf.group_by(key_map[key_kind], maintain_order=mo).agg(*aggs).collect(engine=engine)
    return sorted(int(v) for v in out["val"].to_list())


def observed(p):
    return _run(p, engine=p["engine"])


def expected(p):
    # Grouping by a constant puts every row into one group (zero rows produce zero groups).
    n = p["n"]
    key_kind = p.get("key", "lit_str")
    agg_kind = p.get("agg", "len")
    if key_kind == "col":
        if p.get("nulls"):
            vals = [None if i % 2 == 0 else str(i) for i in range(n)]
        else:
            vals = [str(i) for i in range(n)]
        counts = {}
        for v in vals:
            counts[v] = counts.get(v, 0) + 1
        out = list(counts.values())
        if agg_kind == "len_plus_1":
            out = [c + 1 for c in out]
        elif agg_kind == "col_count":
            out = [0 if k is None else c for k, c in counts.items()]
        return sorted(out)
    if n == 0:
        return []
    if agg_kind == "len_plus_1":
        return [n + 1]
    if agg_kind == "col_count":
        if p.get("nulls"):
            return [sum(1 for i in range(n) if i % 2 != 0)]
        return [n]
    return [n]
