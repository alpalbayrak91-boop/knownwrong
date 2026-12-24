"""Order-sensitive expressions are misaligned when a trailing op drops order.

Polars issue #24355, fixed by #24354 (affects Polars 1.33.0 only).
"""


def cases():
    keys = ["A", "B", "C", "D", "E"]
    return [
        ("default trailing unique, string Series", True,
         {"keys": keys, "values": ["A", "B", "C", "D", "E"], "expr": "lit_series", "mode": "default"}),
        ("default trailing unique, integer Series", True,
         {"keys": keys, "values": [10, 20, 30, 40, 50], "expr": "lit_series", "mode": "default"}),
        ("default trailing unique, int_range", True,
         {"keys": keys, "values": [0, 1, 2, 3, 4], "expr": "int_range", "mode": "default"}),
        ("trailing sort(a) with lit(Series)", True,
         {"keys": keys, "values": ["E", "D", "C", "B", "A"], "expr": "lit_series", "mode": "sort"}),
        ("no trailing unique", False,
         {"keys": keys, "values": ["A", "B", "C", "D", "E"], "expr": "lit_series", "mode": "none"}),
        ("order-preserving trailing unique", False,
         {"keys": keys, "values": ["A", "B", "C", "D", "E"], "expr": "lit_series", "mode": "ordered"}),
        ("scalar literal with default trailing unique", False,
         {"keys": keys, "values": [7, 7, 7, 7, 7], "expr": "lit_scalar", "mode": "default"}),
        ("collect before trailing unique", False,
         {"keys": keys, "values": ["A", "B", "C", "D", "E"], "expr": "lit_series", "mode": "materialized"}),
    ]


def _make_expr(pl, p):
    kind = p.get("expr", "lit_series")
    if kind == "lit_series":
        return pl.lit(pl.Series("v", p["values"]))
    if kind == "lit_scalar":
        return pl.lit(p["values"][0] if p["values"] else 0)
    if kind == "int_range":
        return pl.int_range(pl.len())
    if kind == "arange":
        return pl.arange(0, pl.len())
    if kind == "row_index":
        return pl.row_index().cast(pl.Int64)
    return pl.lit(p["values"], dtype=pl.List(pl.Int64)).explode()


def observed(p):
    import polars as pl

    lf = pl.DataFrame({"a": p["keys"]}).lazy().unique(maintain_order=True)
    lf = lf.with_columns(_make_expr(pl, p).alias("v"))
    mode = p["mode"]
    if mode == "materialized":
        df = lf.collect().unique().sort("a")
    else:
        if mode == "default":
            lf = lf.unique()
        elif mode == "ordered":
            lf = lf.unique(maintain_order=True)
        elif mode == "keep_last":
            lf = lf.unique(keep="last")
        elif mode == "keep_first":
            lf = lf.unique(keep="first")
        elif mode == "keep_none":
            lf = lf.unique(keep="none")
        elif mode == "subset_a":
            lf = lf.unique(subset=["a"])
        elif mode == "sort":
            lf = lf.sort("a")
        df = lf.collect().sort("a")
    return [df["a"].to_list(), df["v"].to_list()]


def expected(p):
    keys = p["keys"]
    kind = p.get("expr", "lit_series")
    if kind in ("int_range", "arange", "row_index"):
        vals = list(range(len(keys)))
    elif kind == "lit_scalar":
        v = p["values"][0] if p["values"] else 0
        vals = [v] * len(keys)
    else:
        vals = p["values"]
    rows = sorted(zip(keys, vals), key=lambda row: row[0])
    return [[row[0] for row in rows], [row[1] for row in rows]]
