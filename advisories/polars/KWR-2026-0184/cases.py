"""polars list.agg(pl.element().explode()) reuses outer offsets when total exploded length matches inner-list count."""


def cases():
    return [
        ("empty first row, then two values", True,
         {"rows": [[[]], [[1, 2]]], "api": "Series", "dtype": "i64", "empty_as_null": False, "keep_nulls": True}),
        ("three rows with total exploded == total inner lists", True,
         {"rows": [[[]], [[1, 2]], [[3]]], "api": "Expr", "dtype": "i64", "empty_as_null": False, "keep_nulls": True}),
        ("multi-inner-list rows shifting boundary", True,
         {"rows": [[[1], []], [[2, 3]]], "api": "Series", "dtype": "i64", "empty_as_null": False, "keep_nulls": True}),
        ("keep_nulls=False drops null inner list to match count", True,
         {"rows": [[None], [[1, 2]]], "api": "Series", "dtype": "i64", "empty_as_null": False, "keep_nulls": False}),
        ("string inner lists", True,
         {"rows": [[[]], [["a", "b"]]], "api": "Expr", "dtype": "str", "empty_as_null": False, "keep_nulls": True}),
        ("total exploded differs from inner-list count", False,
         {"rows": [[[]], [[1, 2, 3]]], "api": "Series", "dtype": "i64", "empty_as_null": False, "keep_nulls": True}),
        ("every row keeps its length", False,
         {"rows": [[[1]], [[2]]], "api": "Series", "dtype": "i64", "empty_as_null": False, "keep_nulls": True}),
    ]


def observed(p):
    import polars as pl

    inner = pl.String if p["dtype"] == "str" else pl.Int64
    s = pl.Series("a", p["rows"], dtype=pl.List(pl.List(inner)))
    expr = pl.element().explode(empty_as_null=p["empty_as_null"], keep_nulls=p["keep_nulls"])
    if p["api"] == "Expr":
        return pl.DataFrame({"a": s}).select(pl.col("a").list.agg(expr))["a"].to_list()
    return s.list.agg(expr).to_list()


def _explode_row(row, empty_as_null, keep_nulls):
    out = []
    for inner in row:
        if inner is None:
            if keep_nulls:
                out.append(None)
        elif len(inner) == 0:
            if empty_as_null:
                out.append(None)
        else:
            out.extend(inner)
    return out


def expected(p):
    return [
        _explode_row(row, p["empty_as_null"], p["keep_nulls"])
        for row in p["rows"]
    ]
