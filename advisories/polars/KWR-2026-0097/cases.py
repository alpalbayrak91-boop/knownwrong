"""polars#27820: lazy select with a column slice pushes the slice past pl.len()."""


def cases():
    return [
        ("first() with pl.len()", True,
         {"a": [1, 2, 3, 4], "slice": "first", "k": 1}),
        ("last() with pl.len()", True,
         {"a": [1, 2, 3, 4], "slice": "last", "k": 1}),
        ("head(2) with pl.len()", True,
         {"a": [10, 20, 30, 40, 50], "slice": "head", "k": 2}),
        ("tail(2) with pl.len()", True,
         {"a": [10, 20, 30, 40, 50], "slice": "tail", "k": 2}),
        ("slice(1, 2) with pl.len()", True,
         {"a": [10, 20, 30, 40, 50], "slice": "slice", "offset": 1, "k": 2}),
        ("first() with pl.len() and scalar literal", True,
         {"a": [1, 2, 3, 4], "slice": "first", "k": 1, "extra": "lit"}),
        ("first() with pl.len() on streaming engine", True,
         {"a": [1, 2, 3, 4], "slice": "first", "k": 1, "engine": "streaming"}),
        ("first() with cast pl.len()", True,
         {"a": [1, 2, 3, 4], "slice": "first", "k": 1, "len_op": "cast"}),
        ("eager DataFrame.select is unaffected", False,
         {"a": [1, 2, 3, 4], "slice": "first", "k": 1, "container": "dataframe"}),
        ("non-slice aggregation max() with pl.len()", False,
         {"a": [1, 2, 3, 4], "slice": "max", "k": 1}),
        ("extra max() blocks slice pushdown", False,
         {"a": [1, 2, 3, 4], "slice": "first", "k": 1, "extra": "max"}),
        ("head(k) covering all rows matches full len", False,
         {"a": [1, 2, 3, 4], "slice": "head", "k": 4}),
        ("slice_pushdown=False is unaffected", False,
         {"a": [1, 2, 3, 4], "slice": "first", "k": 1, "slice_pushdown": False}),
    ]


def _slice_py(a, off, k):
    n = len(a)
    if off < 0:
        start = n + off
        end = start + k
        if end <= 0 or k <= 0:
            return []
        return a[max(0, start):end]
    return a[off:off + k]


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
    extra = p.get("extra")
    if extra == "max":
        exprs["m"] = col.max()
    elif extra == "col":
        exprs["c"] = col
    elif extra == "lit":
        exprs["lit"] = pl.lit(99)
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
        s = _slice_py(a, p.get("offset", 0), p["k"])[0]
    else:
        s = max(a)
    return {"s": s, "n": len(a)}
