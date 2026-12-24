"""Sorting a 1-row Categorical DataFrame/LazyFrame or Expr.sort_by resets its physical code to 0."""


def cases():
    return [
        ("DF.slice(1).sort('x') 1 row nonzero", True,
         {"api": "df_sort", "method": "slice", "values": ["a", "b"], "offset": 1, "sort": True, "by": "x", "ordering": "lexical", "descending": False, "nulls_last": False}),
        ("DF.tail(1).sort('x') 3 cats physical", True,
         {"api": "df_sort", "method": "tail", "values": ["a", "b", "c"], "offset": 2, "sort": True, "by": "x", "ordering": "physical", "descending": True, "nulls_last": True}),
        ("DF.filter.sort('x') 1 row nonzero", True,
         {"api": "df_sort", "method": "filter", "values": ["a", "b", "c"], "offset": 1, "sort": True, "by": "x", "ordering": "lexical", "descending": False, "nulls_last": False}),
        ("LazyFrame.slice(1).sort('x').collect()", True,
         {"api": "lf_sort", "method": "slice", "values": ["a", "b"], "offset": 1, "sort": True, "by": "x", "ordering": "lexical", "descending": False, "nulls_last": False}),
        ("Expr.sort_by on 1-row slice", True,
         {"api": "expr_sort_by", "method": "slice", "values": ["a", "b"], "offset": 1, "sort": True, "by": "y", "ordering": "lexical", "descending": False, "nulls_last": False}),
        ("DF.slice(1).sort('y', descending=True)", True,
         {"api": "df_sort", "method": "slice", "values": ["a", "b"], "offset": 1, "sort": True, "by": "y", "ordering": "lexical", "descending": True, "nulls_last": False}),
        ("DF.slice(1) no sort", False,
         {"api": "df_sort", "method": "slice", "values": ["a", "b"], "offset": 1, "sort": False, "by": "x", "ordering": "lexical", "descending": False, "nulls_last": False}),
        ("DF.slice(1).sort('x') 2 remaining rows", False,
         {"api": "df_sort", "method": "slice", "values": ["a", "b", "c"], "offset": 1, "sort": True, "by": "x", "ordering": "lexical", "descending": False, "nulls_last": False}),
        ("DF.head(1).sort('x') surviving code 0", False,
         {"api": "df_sort", "method": "head", "values": ["a", "b"], "offset": 0, "sort": True, "by": "x", "ordering": "lexical", "descending": False, "nulls_last": False}),
        ("Series.slice(1).sort() unaffected", False,
         {"api": "series_sort", "method": "slice", "values": ["a", "b"], "offset": 1, "sort": True, "by": "x", "ordering": "lexical", "descending": False, "nulls_last": False}),
        ("DF.slice(1).sort('y') ascending unaffected", False,
         {"api": "df_sort", "method": "slice", "values": ["a", "b"], "offset": 1, "sort": True, "by": "y", "ordering": "lexical", "descending": False, "nulls_last": False}),
        ("Enum DF.slice(1).sort('x') unaffected", False,
         {"api": "df_sort", "method": "slice", "values": ["a", "b"], "offset": 1, "sort": True, "by": "x", "ordering": "enum", "descending": False, "nulls_last": False}),
    ]


def _select_rows(df, method, values, offset, pl):
    if method == "slice":
        return df.slice(offset)
    if method == "tail":
        return df.tail(len(values) - offset)
    if method == "head":
        return df.head(1)
    target = values[offset]
    return df.filter(pl.col("x") == target)


def observed(p):
    import polars as pl

    values = p["values"]
    if p["ordering"] == "enum":
        cats = list(dict.fromkeys(v for v in values if v is not None))
        dtype = pl.Enum(cats)
    else:
        dtype = pl.Categorical(p["ordering"])
    df = pl.DataFrame({"x": pl.Series("x", values, dtype=dtype), "y": list(range(len(values)))})
    orig_codes = {v: int(c) for v, c in zip(values, df["x"].to_physical().to_list()) if v is not None}

    api = p["api"]
    if api == "series_sort":
        sub = _select_rows(df, p["method"], values, p["offset"], pl)["x"]
        out_s = sub.sort(descending=p["descending"], nulls_last=p["nulls_last"]) if p["sort"] else sub
    elif api == "expr_sort_by":
        sub = _select_rows(df, p["method"], values, p["offset"], pl)
        out_s = (
            sub.select(pl.col("x").sort_by("y", descending=p["descending"], nulls_last=p["nulls_last"]))["x"]
            if p["sort"]
            else sub["x"]
        )
    elif api == "lf_sort":
        sub = _select_rows(df, p["method"], values, p["offset"], pl).lazy()
        if p["sort"]:
            keys = ["x"] if p["by"] == "x" else ["y", "x"] if p["by"] == "y_x" else ["y"]
            sub = sub.sort(keys, descending=p["descending"], nulls_last=p["nulls_last"])
        out_s = sub.collect()["x"]
    else:
        sub = _select_rows(df, p["method"], values, p["offset"], pl)
        if p["sort"]:
            keys = ["x"] if p["by"] == "x" else ["y", "x"] if p["by"] == "y_x" else ["y"]
            sub = sub.sort(keys, descending=p["descending"], nulls_last=p["nulls_last"])
        out_s = sub["x"]

    out_vals = out_s.to_list()
    out_phys = out_s.to_physical().to_list()
    return [None if v is None else int(c) - orig_codes[v] for v, c in zip(out_vals, out_phys)]


def expected(p):
    values = p["values"]
    method, offset = p["method"], p["offset"]
    if method == "head":
        remaining = values[:1]
    elif method == "filter":
        target = values[offset]
        remaining = [v for v in values if v == target]
    else:
        remaining = values[offset:]
    deltas = [None if v is None else 0 for v in remaining]
    if p["sort"]:
        if p["api"] == "series_sort" or (p["api"] in ("df_sort", "lf_sort") and p["by"] == "x"):
            nulls = [d for d in deltas if d is None]
            non_nulls = [d for d in deltas if d is not None]
            deltas = (non_nulls + nulls) if p["nulls_last"] else (nulls + non_nulls)
        elif p["descending"]:
            deltas = list(reversed(deltas))
    return deltas
