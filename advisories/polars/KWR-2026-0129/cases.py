"""polars grouped/windowed min/max/arg_min/arg_max/min_by/max_by after in-group reorder on a sorted-flagged column."""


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
        ("reverse().min_by() on sorted asc int", True,
         {"g": [1, 1, 1], "x": [1, 2, 3], "dtype": "int", "sorted": "asc", "reorder": "reverse", "agg": "min_by"}),
        ("reverse().max_by() on sorted asc int", True,
         {"g": [1, 1, 1], "x": [1, 2, 3], "dtype": "int", "sorted": "asc", "reorder": "reverse", "agg": "max_by"}),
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
    y = list(range(len(p["g"])))
    df = pl.DataFrame({"g": p["g"], "x": p["x"], "y": y}, schema={"g": pl.Int64, "x": dt, "y": pl.Int64})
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
        if agg_name in ("min_by", "max_by"):
            expr = getattr(pl.col("y"), agg_name)(pl.col("x")).over("g", order_by=order)
        else:
            expr = getattr(pl.col("x"), agg_name)().over("g", order_by=order)
        out = df.select(expr.alias("out"))
        return out["out"].to_list()

    ex = pl.col("x")
    ey = pl.col("y")
    if reorder == "reverse":
        ex = ex.reverse()
        ey = ey.reverse()
    elif reorder == "sort_opposite":
        desc = p["sorted"] != "desc"
        ex = ex.sort(descending=desc)
        ey = ey.sort_by("x", descending=desc)
    elif reorder == "sort_by_head2":
        desc = p["sorted"] != "desc"
        ex = ex.sort_by("x", descending=desc).head(2)
        ey = ey.sort_by("x", descending=desc).head(2)

    if agg_name in ("min_by", "max_by"):
        agg = getattr(ey, agg_name)(ex).alias("out")
    else:
        agg = getattr(ex, agg_name)().alias("out")
    out = df.group_by("g", maintain_order=True).agg(agg).sort("g")
    return out["out"].to_list()


def observed(p):
    return _run(p, rebuild=False)


def _eval_group(vals, ys, agg_name, sorted_flag, reorder, dtype):
    if agg_name == "min":
        return min(vals)
    if agg_name == "max":
        return max(vals)
    # Without in-group reorder, Polars uses the sorted fast path on both affected
    # and fixed releases, returning the last index on ties for asc+max or desc+min
    # (except float max/arg_max/max_by, which always scans because of NaN).
    use_last_tie = (
        reorder == "none"
        and not (dtype == "float" and agg_name in ("arg_max", "max_by"))
        and (
            (sorted_flag == "asc" and agg_name in ("arg_max", "max_by"))
            or (sorted_flag == "desc" and agg_name in ("arg_min", "min_by"))
        )
    )
    if agg_name in ("arg_min", "min_by"):
        target = min(vals)
        idx = len(vals) - 1 - vals[::-1].index(target) if use_last_tie else vals.index(target)
        return idx if agg_name == "arg_min" else ys[idx]
    target = max(vals)
    idx = len(vals) - 1 - vals[::-1].index(target) if use_last_tie else vals.index(target)
    return idx if agg_name == "arg_max" else ys[idx]


def expected(p):
    agg_name = p["agg"]
    reorder = p["reorder"]
    sorted_flag = p["sorted"]
    groups = {}
    for idx, (g, x) in enumerate(zip(p["g"], p["x"])):
        groups.setdefault(g, []).append((x, idx))

    if reorder == "window_order_by":
        out = []
        for g in p["g"]:
            pairs = list(reversed(groups[g]))
            vals = [v for v, _ in pairs]
            ys = [i for _, i in pairs]
            out.append(_eval_group(vals, ys, agg_name, sorted_flag, reorder, p["dtype"]))
        return out

    out = []
    for g in sorted(groups):
        pairs = list(groups[g])
        if reorder == "reverse":
            pairs = list(reversed(pairs))
        elif reorder == "sort_opposite":
            pairs = sorted(pairs, key=lambda t: t[0], reverse=(sorted_flag != "desc"))
        elif reorder == "sort_by_head2":
            pairs = sorted(pairs, key=lambda t: t[0], reverse=(sorted_flag != "desc"))[:2]
        vals = [v for v, _ in pairs]
        ys = [i for _, i in pairs]
        out.append(_eval_group(vals, ys, agg_name, sorted_flag, reorder, p["dtype"]))
    return out
