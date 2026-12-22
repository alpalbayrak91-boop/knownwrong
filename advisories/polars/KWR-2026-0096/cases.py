"""polars: windowed cum_sum of a scalar literal reads uninitialized group state."""


def cases():
    return [
        ("literal cum_sum over interleaved groups", True,
         {"groups": ["a", "a", "a", "b", "b", "a"], "value": 1}),
        ("literal cum_sum over another grouping", True,
         {"groups": ["x", "y", "x", "x"], "value": 2}),
        ("literal cum_sum over a single group", True,
         {"groups": ["a", "a", "a"], "value": 3}),
        ("literal cum_sum without over", False,
         {"groups": ["x", "y", "x", "x"], "value": 2, "over": False}),
        ("materialized column cum_sum over groups", False,
         {"groups": ["a", "a", "a", "b", "b", "a"], "value": 1, "column": True}),
        ("materialized column cum_sum over one group", False,
         {"groups": ["a", "a", "a"], "value": 3, "column": True}),
    ]


def observed(p):
    import polars as pl

    df = pl.DataFrame({"group": p["groups"]})
    expr = pl.lit(p["value"])
    if p.get("column"):
        df = df.with_columns(expr.alias("v"))
        expr = pl.col("v")
    expr = expr.cum_sum()
    if p.get("over", True):
        expr = expr.over("group")
    return df.with_columns(expr.alias("out"))["out"].to_list()


def expected(p):
    # cum_sum is documented as "Get an array with the cumulative sum computed
    # at every element." A scalar literal has only one element, so its cumulative
    # sum is the literal itself; the scalar result is broadcast to all output rows.
    if not p.get("column"):
        return [p["value"]] * len(p["groups"])

    # A materialized column instead has one element per row. Its running sum
    # restarts for each over("group") partition while retaining original row order.
    out = []
    seen = {}
    total = 0
    for group in p["groups"]:
        if p.get("over", True):
            seen[group] = seen.get(group, 0) + 1
            out.append(seen[group] * p["value"])
        else:
            total += p["value"]
            out.append(total)
    return out
