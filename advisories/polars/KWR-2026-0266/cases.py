"""A lazy filter is pushed past unnest when the struct column and a field share a name."""


def cases():
    return [
        ("value_counts collision, is_null", True,
         {"source": "value_counts", "values": [1, 1, None, 2, 3], "struct": "a", "filter_col": "a", "pred": "is_null", "target": None, "pushdown": True}),
        ("value_counts collision, == 1", True,
         {"source": "value_counts", "values": [1, 1, None, 2, 3], "struct": "a", "filter_col": "a", "pred": "eq", "target": 1, "pushdown": True}),
        ("pl.struct collision on field a, != 1", True,
         {"source": "struct_expr", "values": [1, 2, 3], "struct": "a", "filter_col": "a", "pred": "ne", "target": 1, "pushdown": True}),
        ("pl.struct collision on field b, == 20", True,
         {"source": "struct_expr", "values": [1, 2, 3], "struct": "b", "filter_col": "b", "pred": "eq", "target": 20, "pushdown": True}),
        ("literal struct collision, strings is_null", True,
         {"source": "literal", "values": ["x", None, "x", "y", None], "struct": "a", "filter_col": "a", "pred": "is_null", "target": None, "pushdown": True}),
        ("distinct struct name, is_null", False,
         {"source": "value_counts", "values": [1, 1, None, 2, 3], "struct": "stats", "filter_col": "a", "pred": "is_null", "target": None, "pushdown": True}),
        ("filter on non-colliding field b", False,
         {"source": "struct_expr", "values": [1, 2, 3], "struct": "a", "filter_col": "b", "pred": "eq", "target": 10, "pushdown": True}),
        ("predicate_pushdown=False", False,
         {"source": "value_counts", "values": [1, 1, None, 2, 3], "struct": "a", "filter_col": "a", "pred": "eq", "target": 1, "pushdown": False}),
    ]


def _make_expr(p):
    import polars as pl

    col = pl.col(p["filter_col"])
    pred = p["pred"]
    if pred == "is_null":
        return col.is_null()
    if pred == "is_not_null":
        return col.is_not_null()
    if pred == "eq":
        return col == p["target"]
    return col != p["target"]


def _build_lf(p):
    import polars as pl

    src = p["source"]
    sname = p["struct"]
    if src == "value_counts":
        c = pl.col("a").value_counts()
        if sname != "a":
            c = c.alias(sname)
        return pl.DataFrame({"a": p["values"]}).lazy().select(c).unnest(sname)
    if src == "struct_expr":
        b_vals = [10 * (i + 1) for i in range(len(p["values"]))]
        return pl.DataFrame({"a": p["values"], "b": b_vals}).lazy().select(pl.struct(["a", "b"]).alias(sname)).unnest(sname)
    b_vals = [10 * (i + 1) for i in range(len(p["values"]))]
    rows = [{"a": v, "b": b} for v, b in zip(p["values"], b_vals)]
    return pl.DataFrame({sname: rows}).lazy().unnest(sname)


def observed(p):
    out = _build_lf(p).filter(_make_expr(p)).collect(predicate_pushdown=p["pushdown"])
    rows = [(r[0], int(r[1])) for r in out.rows()]
    return sorted(rows, key=lambda r: (r[0] is None, str(r[0]), r[1]))


def expected(p):
    vals = p["values"]
    if p["source"] == "value_counts":
        counts = {}
        for v in vals:
            counts[v] = counts.get(v, 0) + 1
        rows = list(counts.items())
    else:
        rows = [(v, 10 * (i + 1)) for i, v in enumerate(vals)]
    idx = 0 if p["filter_col"] == "a" else 1
    pred = p["pred"]
    target = p["target"]
    if pred == "is_null":
        kept = [r for r in rows if r[idx] is None]
    elif pred == "is_not_null":
        kept = [r for r in rows if r[idx] is not None]
    elif pred == "eq":
        kept = [r for r in rows if r[idx] is not None and r[idx] == target]
    else:
        kept = [r for r in rows if r[idx] is not None and r[idx] != target]
    return sorted(kept, key=lambda r: (r[0] is None, str(r[0]), r[1]))
