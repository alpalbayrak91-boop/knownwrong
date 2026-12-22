"""polars: lazy select(pl.len()) after a select mixing first() and a plain column returns 1."""


def cases():
    return [
        ("first + col, len, 3 rows", True, {"n": 3, "exprs": ["first", "col"]}),
        ("first + col, len, 5 rows", True, {"n": 5, "exprs": ["first", "col"]}),
        ("col + first, len, 4 rows", True, {"n": 4, "exprs": ["col", "first"]}),
        ("first + col, len, 2 rows", True, {"n": 2, "exprs": ["first", "col"]}),
        ("first + col, len, 1 row is already 1", False, {"n": 1, "exprs": ["first", "col"]}),
        ("only col, len", False, {"n": 3, "exprs": ["col"]}),
        ("col + col, len", False, {"n": 4, "exprs": ["col", "col"]}),
        ("first + col, len on original frame", False, {"n": 3, "exprs": ["first", "col"], "direct": True}),
    ]


def observed(p):
    import polars as pl

    lf = pl.LazyFrame({"a": list(range(p["n"]))})
    if p.get("direct"):
        return int(lf.select(pl.len()).collect().item())

    exprs = []
    for i, e in enumerate(p["exprs"]):
        if e == "first":
            exprs.append(pl.first("a"))
        else:
            # distinct output names so the projection is valid on every release
            exprs.append(pl.col("a").alias("b" if i == 0 else "b%d" % i))
    q = lf.select(*exprs)
    return int(q.select(pl.len()).collect().item())


def expected(p):
    # pl.len() is the number of rows of the frame it is called on. The intermediate
    # select mixes an aggregation (first) with a plain column expression, so it is
    # not a pure aggregation: it keeps one row per input row (the first value is
    # broadcast), hence the frame still has n rows and len() must be n.
    # A select containing only plain columns also has n rows.
    return p["n"]
