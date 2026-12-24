import random


def sample(rng: random.Random):
    dtype = rng.choice(["int", "float", "str", "bool"])
    sorted_flag = rng.choice(["asc", "desc", "none"])
    reorder = rng.choice(["none", "reverse", "sort_opposite", "sort_by_head2", "window_order_by"])
    agg = rng.choice(["min", "max", "arg_min", "arg_max", "min_by", "max_by"])
    if dtype == "bool":
        agg = rng.choice(["min", "max"])
    n_groups = rng.choice([1, 2])
    g = []
    x = []
    base = 0
    for gi in range(1, n_groups + 1):
        size = rng.choice([1, 2, 3, 4])
        if size == 1:
            vals = [rng.choice([False, True])] if dtype == "bool" else [base + 1]
        elif dtype == "bool":
            vals = [False] + [True] * (size - 1) if rng.random() < 0.7 else [True] * size
        elif rng.random() < 0.2:
            # Constant group to test tie-breaking on arg_min/arg_max/min_by/max_by
            vals = [base + 1] * size
        elif rng.random() < 0.25:
            # Group with duplicate extremes
            vals = sorted([base + rng.randint(0, max(1, size - 2)) for _ in range(size)])
        else:
            vals = [base + i for i in range(size)]
        g.extend([gi] * size)
        x.extend(vals)
        base += size + 1

    if dtype == "float":
        x = [float(v) for v in x]
    elif dtype == "str":
        alpha = "abcdefghijklmnop"
        x = [alpha[v % len(alpha)] for v in x]

    if sorted_flag == "desc":
        x = sorted(x, reverse=True)
        g = sorted(g)
    elif sorted_flag == "none":
        rng.shuffle(x)
        if dtype == "bool" and (x == sorted(x) or x == sorted(x, reverse=True)):
            x = [True, False, True]
            g = [1, 1, 1]

    return {
        "g": g,
        "x": x,
        "dtype": dtype,
        "sorted": sorted_flag,
        "reorder": reorder,
        "agg": agg,
    }


def _reordered_groups(p):
    groups = {}
    for g, x in zip(p["g"], p["x"]):
        groups.setdefault(g, []).append(x)
    reorder = p["reorder"]
    out = []
    for g in sorted(groups):
        vals = list(groups[g])
        if reorder in ("reverse", "window_order_by"):
            vals = list(reversed(vals))
        elif reorder == "sort_opposite":
            vals = sorted(vals, reverse=(p["sorted"] != "desc"))
        elif reorder == "sort_by_head2":
            vals = sorted(vals, reverse=(p["sorted"] != "desc"))[:2]
        out.append(vals)
    return out


def applies(p):
    if p["sorted"] == "none" or p["reorder"] == "none":
        return False
    agg = p["agg"]
    if p["dtype"] == "float" and agg in ("max", "arg_max", "max_by"):
        return False
    last_end_tie_bug = (
        (p["sorted"] == "asc" and agg in ("arg_max", "max_by"))
        or (p["sorted"] == "desc" and agg in ("arg_min", "min_by"))
    )
    for vals in _reordered_groups(p):
        if len(vals) < 2:
            continue
        if min(vals) != max(vals):
            return True
        if last_end_tie_bug:
            return True
    return False


def workaround(p):
    import polars as pl

    dtype_map = {"int": pl.Int64, "float": pl.Float64, "str": pl.String, "bool": pl.Boolean}
    dt = dtype_map[p["dtype"]]
    y = list(range(len(p["g"])))
    df = pl.DataFrame({"g": p["g"], "x": p["x"], "y": y}, schema={"g": pl.Int64, "x": dt, "y": pl.Int64})
    if p["sorted"] == "asc":
        df = df.with_columns(pl.col("x").set_sorted(descending=False))
    elif p["sorted"] == "desc":
        df = df.with_columns(pl.col("x").set_sorted(descending=True))

    # Only rebuild when reordering; without reorder, sorted fast-path tie-breaking is intentional.
    if p["reorder"] != "none":
        df = df.with_columns(pl.Series("x", df["x"].to_list(), dtype=df.schema["x"]))

    agg_name = p["agg"]
    reorder = p["reorder"]
    if reorder == "window_order_by":
        order = pl.int_range(pl.len(), 0, -1)
        if agg_name in ("min_by", "max_by"):
            expr = getattr(pl.col("y"), agg_name)(pl.col("x")).over("g", order_by=order)
        else:
            expr = getattr(pl.col("x"), agg_name)().over("g", order_by=order)
        return df.select(expr.alias("out"))["out"].to_list()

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
    return df.group_by("g", maintain_order=True).agg(agg).sort("g")["out"].to_list()
