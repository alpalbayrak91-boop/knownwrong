"""polars grouped/windowed min/max/arg_min/arg_max after in-group reorder on a sorted-flagged column."""


def cases():
    return [
        ("sort_by(desc).head(2).min() on sorted asc int", True,
         {"g": [1, 1, 1], "x": [1, 2, 3], "dtype": "int", "sorted": "asc", "reorder": "sort_by_head2", "agg": "min"}),
        ("reverse().max() on sorted asc int", True,
         {"g": [1, 1, 1, 2, 2, 2], "x": [1, 2, 3, 4, 5, 6], "dtype": "int", "sorted": "asc", "reorder": "reverse", "agg": "max"}),
        ("reverse().arg_min() on sorted asc str", True,
         {"g": [1, 1, 1], "x": ["a", "b", "c"], "dtype": "str", "sorted": "asc", "reorder": "reverse", "agg": "arg_min"}),
        ("reverse().min() on sorted asc float", True,
         {"g": [1, 1, 1], "x": [1.0, 2.0, 3.0], "dtype": "float", "sorted": "asc", "reorder": "reverse", "agg": "min"}),
        ("window min().over(g, order_by=-x) on sorted asc int", True,
         {"g": [1, 1, 1], "x": [1, 2, 3], "dtype": "int", "sorted": "asc", "reorder": "window_order_by", "agg": "min"}),
        ("reverse().min() on unsorted int", False,
         {"g": [1, 1, 1], "x": [2, 3, 1], "dtype": "int", "sorted": "none", "reorder": "reverse", "agg": "min"}),
        ("reverse().max() on sorted asc float (exempt)", False,
         {"g": [1, 1, 1], "x": [1.0, 2.0, 3.0], "dtype": "float", "sorted": "asc", "reorder": "reverse", "agg": "max"}),
        ("identity min() on sorted asc int", False,
         {"g": [1, 1, 1], "x": [1, 2, 3], "dtype": "int", "sorted": "asc", "reorder": "none", "agg": "min"}),
    ]


def _run(p, rebuild=False):
    import polars as pl

    dtype_map = {"int": pl.Int64, "float": pl.Float64, "str": pl.String, "bool": pl.Boolean}
    dt = dtype_map[p["dtype"]]
    df = pl.DataFrame({"g": p["g"], "x": p["x"]}, schema={"g": pl.Int64, "x": dt})
    if p["sorted"] == "asc":
        df = df.with_columns(pl.col("x").set_sorted(descending=False))
    elif p["sorted"] == "desc":
        df = df.with_columns(pl.col("x").set_sorted(descending=True))

    if rebuild:
        df = df.with_columns(pl.Series("x", df["x"].to_list(), dtype=df.schema["x"]))

    agg_name = p["agg"]
    reorder = p["reorder"]
    if reorder == "window_order_by":
        order = pl.int_range(pl.len(), 0, -1)
        expr = getattr(pl.col("x"), agg_name)().over("g", order_by=order)
        out = df.select(expr.alias("x"))
        return out["x"].to_list()

    e = pl.col("x")
    if reorder == "reverse":
        e = e.reverse()
    elif reorder == "sort_opposite":
        e = e.sort(descending=(p["sorted"] != "desc"))
    elif reorder == "sort_by_head2":
        e = e.sort_by("x", descending=(p["sorted"] != "desc")).head(2)
    agg = getattr(e, agg_name)()
    out = df.group_by("g", maintain_order=True).agg(agg).sort("g")
    return out["x"].to_list()


def observed(p):
    return _run(p, rebuild=False)


def expected(p):
    agg_name = p["agg"]
    reorder = p["reorder"]
    if reorder == "window_order_by":
        groups = {}
        for g, x in zip(p["g"], p["x"]):
            groups.setdefault(g, []).append(x)
        out = []
        for g in p["g"]:
            vals = list(reversed(groups[g]))
            if agg_name == "min":
                out.append(min(vals))
            elif agg_name == "max":
                out.append(max(vals))
            elif agg_name == "arg_min":
                out.append(vals.index(min(vals)))
            else:
                out.append(vals.index(max(vals)))
        return out

    groups = {}
    for g, x in zip(p["g"], p["x"]):
        groups.setdefault(g, []).append(x)
    out = []
    for g in sorted(groups):
        vals = list(groups[g])
        if reorder == "reverse":
            vals = list(reversed(vals))
        elif reorder == "sort_opposite":
            vals = sorted(vals, reverse=(p["sorted"] != "desc"))
        elif reorder == "sort_by_head2":
            vals = sorted(vals, reverse=(p["sorted"] != "desc"))[:2]
        if agg_name == "min":
            out.append(min(vals))
        elif agg_name == "max":
            out.append(max(vals))
        elif agg_name == "arg_min":
            out.append(vals.index(min(vals)))
        else:
            out.append(vals.index(max(vals)))
    return out
