"""polars count() counts inner nulls when applied to a per-group aggregated list in group_by or over."""


def cases():
    return [
        ("over cum_sum().count() with null", True,
         {"ctx": "over", "transform": "cum_sum", "g": [1, 1, 1], "x": [1, 2, None]}),
        ("group_by cum_sum().count() with null", True,
         {"ctx": "group_by", "transform": "cum_sum", "g": [1, 1, 1, 2, 2], "x": [1, 2, None, 4, 5]}),
        ("over cum_min().count() with null", True,
         {"ctx": "over", "transform": "cum_min", "g": [1, 1, 1], "x": [1, 2, None]}),
        ("group_by shift(1).count() on non-null input", True,
         {"ctx": "group_by", "transform": "shift", "g": [1, 1, 1], "x": [1, 2, 3]}),
        ("over diff().count() on non-null input", True,
         {"ctx": "over", "transform": "diff", "g": [1, 1, 1], "x": [1, 2, 3]}),
        ("over cum_sum().count() without nulls", False,
         {"ctx": "over", "transform": "cum_sum", "g": [1, 1, 1], "x": [1, 2, 3]}),
        ("over plain count() with null", False,
         {"ctx": "over", "transform": "plain", "g": [1, 1, 1], "x": [1, 2, None]}),
        ("group_by sort().count() with null", False,
         {"ctx": "group_by", "transform": "sort", "g": [1, 1, 1], "x": [1, 2, None]}),
    ]


def _expr(transform):
    import polars as pl

    e = pl.col("x")
    if transform == "cum_sum":
        return e.cum_sum()
    if transform == "cum_max":
        return e.cum_max()
    if transform == "cum_min":
        return e.cum_min()
    if transform == "shift":
        return e.shift(1)
    if transform == "diff":
        return e.diff()
    if transform == "sort":
        return e.sort()
    return e


def observed(p):
    import polars as pl

    df = pl.DataFrame({"g": p["g"], "x": pl.Series(p["x"], dtype=pl.Int64)})
    expr = _expr(p["transform"]).count().alias("c")
    if p["ctx"] == "over":
        out = df.select(expr.over("g"))
    else:
        out = df.group_by("g", maintain_order=True).agg(expr)
    return [int(v) for v in out["c"].to_list()]


def expected(p):
    groups = {}
    order = []
    for g, x in zip(p["g"], p["x"]):
        if g not in groups:
            order.append(g)
            groups[g] = []
        groups[g].append(x)

    counts = {}
    t = p["transform"]
    for g, vals in groups.items():
        if t in ("plain", "cum_sum", "cum_max", "cum_min", "sort"):
            counts[g] = sum(1 for v in vals if v is not None)
        elif t == "shift":
            shifted = [None] + vals[:-1]
            counts[g] = sum(1 for v in shifted if v is not None)
        elif t == "diff":
            diffed = [None] + [
                None if (a is None or b is None) else b - a
                for a, b in zip(vals, vals[1:])
            ]
            counts[g] = sum(1 for v in diffed if v is not None)
    if p["ctx"] == "over":
        return [counts[g] for g in p["g"]]
    return [counts[g] for g in order]
