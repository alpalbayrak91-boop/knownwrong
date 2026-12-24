"""polars keeps a stale sorted flag when aggregating a literal column over empty groups."""


def cases():
    return [
        ("interleaved nulls, first + max", True,
         {"keep": [True, False, True, False], "agg": "first", "op": "max"}),
        ("interleaved nulls, mean + n_unique", True,
         {"keep": [True, False, True, False], "agg": "mean", "op": "n_unique"}),
        ("nulls at both ends, last + min", True,
         {"keep": [False, True, False], "agg": "last", "op": "min"}),
        ("nulls at both ends, median + unique_len", True,
         {"keep": [False, True, True, False], "agg": "median", "op": "unique_len"}),
        ("nulls only at the end, max", False,
         {"keep": [True, True, False, False], "agg": "first", "op": "max"}),
        ("nulls only at the start, n_unique", False,
         {"keep": [False, False, True, True], "agg": "first", "op": "n_unique"}),
        ("no empty groups, max", False,
         {"keep": [True, True, True, True], "agg": "first", "op": "max"}),
    ]


def observed(p):
    import polars as pl

    df = pl.DataFrame({"g": list(range(len(p["keep"]))), "keep": p["keep"]}).with_columns(v=pl.lit(5))
    expr = getattr(pl.col("v").filter("keep"), p["agg"])()
    v = df.group_by("g", maintain_order=True).agg(expr)["v"]
    if p["op"] == "max":
        return v.max()
    if p["op"] == "min":
        return v.min()
    if p["op"] == "n_unique":
        return int(v.n_unique())
    return int(v.unique().len())


def expected(p):
    val = 5.0 if p["agg"] in ("mean", "median") else 5
    aggregated = [val if k else None for k in p["keep"]]
    non_null = [x for x in aggregated if x is not None]
    if p["op"] == "max":
        return max(non_null) if non_null else None
    if p["op"] == "min":
        return min(non_null) if non_null else None
    return len(set(aggregated))
