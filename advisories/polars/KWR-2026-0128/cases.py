"""polars keeps the sorted flag on a literal column aggregated over empty groups."""


def cases():
    return [
        ("interleaved nulls, max", True, {"keep": [True, False, True, False], "op": "max"}),
        ("interleaved nulls, n_unique", True, {"keep": [True, False, True, False], "op": "n_unique"}),
        ("nulls at both ends, max", True, {"keep": [False, True, True, False], "op": "max"}),
        ("nulls at both ends, n_unique", True, {"keep": [False, True, True, False], "op": "n_unique"}),
        ("nulls only at the end, max", False, {"keep": [True, True, False, False], "op": "max"}),
        ("nulls only at the end, n_unique", False, {"keep": [True, True, False, False], "op": "n_unique"}),
        ("no empty groups, max", False, {"keep": [True, True, True, True], "op": "max"}),
    ]


def observed(p):
    import polars as pl

    df = pl.DataFrame({"g": [1, 2, 3, 4], "keep": p["keep"]})
    df = df.with_columns(v=pl.lit(5))
    v = df.group_by("g", maintain_order=True).agg(pl.col("v").filter("keep").first())["v"]
    if p["op"] == "max":
        return v.max()
    return int(v.n_unique())


def expected(p):
    # Each group has one row, so aggregation gives 5 for a kept group and None
    # for an empty group. max ignores nulls. Polars documents n_unique as
    # "Count the number of unique values in this Series"; null counts as one
    # distinct value, so [5, None, 5, None] has two unique values.
    aggregated = [5 if keep else None for keep in p["keep"]]
    if p["op"] == "max":
        non_null = [value for value in aggregated if value is not None]
        return max(non_null) if non_null else None
    return len(set(aggregated))
