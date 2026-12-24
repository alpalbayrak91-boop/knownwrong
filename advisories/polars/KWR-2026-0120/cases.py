"""polars: lazy select(pl.len()) after a select mixing a scalar named like the input's last column and a full-height column returns 1."""


def cases():
    # Before Polars 1.16.0, only placing the scalar expression last triggered
    # this bug (see measured.json); keep trigger=True cases in col-first order
    # so they hold on every affected release from 0.20.5 through 1.17.0.
    return [
        ("col + first, len, 4 rows", True,
         {"n": 4, "exprs": ["col", "first"], "scalar": "first"}),
        ("col + sum, len, 5 rows", True,
         {"n": 5, "exprs": ["col", "scalar"], "scalar": "sum"}),
        ("col + max, len, 3 rows", True,
         {"n": 3, "exprs": ["col", "scalar"], "scalar": "max"}),
        ("col + first, len, 2 rows", True,
         {"n": 2, "exprs": ["col", "first"], "scalar": "first"}),
        ("col + first, streaming, 3 rows", True,
         {"n": 3, "exprs": ["col", "first"], "scalar": "first", "streaming": True}),
        ("first + col, len, 1 row is already 1", False,
         {"n": 1, "exprs": ["first", "col"], "scalar": "first"}),
        ("scalar aliased away from last column", False,
         {"n": 4, "exprs": ["col", "first"], "scalar": "first", "alias_scalar": True}),
        ("2-col input where scalar is not last col", False,
         {"n": 4, "exprs": ["col", "first"], "scalar": "first", "two_cols": True}),
        ("only col, len", False,
         {"n": 3, "exprs": ["col"]}),
        ("first + col, len on original frame", False,
         {"n": 3, "exprs": ["first", "col"], "direct": True}),
    ]


def observed(p):
    import polars as pl

    data = {"a": list(range(p["n"]))}
    if p.get("two_cols"):
        data["c"] = list(range(10, 10 + p["n"]))
    lf = pl.LazyFrame(data)
    if p.get("direct"):
        return int(lf.select(pl.len()).collect().item())

    scalar_kind = p.get("scalar", "first")
    exprs = []
    for i, e in enumerate(p["exprs"]):
        if e in ("first", "scalar"):
            if scalar_kind == "first":
                ex = pl.first("a")
            elif scalar_kind == "last":
                ex = pl.last("a")
            elif scalar_kind == "sum":
                ex = pl.sum("a")
            elif scalar_kind == "max":
                ex = pl.max("a")
            else:
                ex = pl.lit(1).alias("a")
            if p.get("alias_scalar"):
                ex = ex.alias("s_out")
            exprs.append(ex)
        else:
            exprs.append(pl.col("a").alias("b" if i == 0 else f"b{i}"))
    q = lf.select(*exprs)
    kw = {}
    if p.get("streaming"):
        kw["streaming"] = True
    if p.get("no_opt"):
        kw["no_optimization"] = True
    return int(q.select(pl.len()).collect(**kw).item())


def expected(p):
    return p["n"]
