"""polars: lazy select with pl.len() next to a slice expression counts the sliced frame."""


def cases():
    return [
        ("first + len, 3 rows", True, {"a": [1, 2, 3], "slice": "first", "k": 1}),
        ("last + len, 4 rows", True, {"a": [1, 2, 3, 4], "slice": "last", "k": 1}),
        ("head(2) + len, 5 rows", True, {"a": [1, 2, 3, 4, 5], "slice": "head", "k": 2}),
        ("tail(2) + len, 4 rows", True, {"a": [1, 2, 3, 4], "slice": "tail", "k": 2}),
        ("slice(1,2) + len, 6 rows", True, {"a": [1, 2, 3, 4, 5, 6], "slice": "slice", "offset": 1, "k": 2}),
        ("first + len, streaming", True, {"a": [1, 2, 3], "slice": "first", "k": 1, "engine": "streaming"}),
        ("max + len, 3 rows (no slice)", False, {"a": [1, 2, 3], "slice": "max", "k": 1}),
        ("first + max + len, 3 rows", False, {"a": [1, 2, 3], "slice": "first", "k": 1, "extra": "max"}),
        ("first + len, 1 row (slice covers frame)", False, {"a": [7], "slice": "first", "k": 1}),
        ("head(3) + len, 3 rows (slice covers frame)", False, {"a": [1, 2, 3], "slice": "head", "k": 3}),
        ("eager DataFrame.select, first + len", False, {"a": [1, 2, 3], "slice": "first", "k": 1, "container": "dataframe"}),
    ]


def observed(p):
    import polars as pl

    df = pl.DataFrame({"a": p["a"]})
    col = pl.col("a")
    kind = p["slice"]
    if kind == "first":
        s = col.first()
    elif kind == "last":
        s = col.last()
    elif kind == "head":
        s = col.head(p["k"])
    elif kind == "tail":
        s = col.tail(p["k"])
    elif kind == "slice":
        s = col.slice(p.get("offset", 0), p["k"])
    else:
        s = col.max()
    exprs = {"s": s}
    if p.get("extra") == "max":
        exprs["m"] = col.max()
    if p.get("extra") == "col":
        exprs["c"] = col
    len_op = p.get("len_op", "len")
    if len_op == "cast":
        exprs["n"] = pl.len().cast(pl.Int64)
    elif len_op == "count":
        exprs["n"] = pl.count()
    else:
        exprs["n"] = pl.len()
    if p.get("container") == "dataframe":
        out = df.select(**exprs).to_dicts()[0]
    else:
        kw = {"engine": p.get("engine", "in-memory")}
        if p.get("slice_pushdown") is False:
            kw["optimizations"] = pl.QueryOptFlags(slice_pushdown=False)
        out = df.lazy().select(**exprs).collect(**kw).to_dicts()[0]
    return {"s": out["s"], "n": int(out["n"])}


def expected(p):
    a = p["a"]
    kind = p["slice"]
    if kind == "first":
        s = a[0]
    elif kind == "last":
        s = a[-1]
    elif kind == "head":
        s = a[: p["k"]][0]
    elif kind == "tail":
        s = a[-p["k"]:][0]
    elif kind == "slice":
        off = p.get("offset", 0)
        s = a[off: off + p["k"]][0]
    else:
        s = max(a)
    return {"s": s, "n": len(a)}
