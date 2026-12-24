import random


def sample(rng: random.Random):
    dtype = rng.choice(["int", "float", "str", "bool"])
    sorted_flag = rng.choice(["asc", "desc", "none"])
    reorder = rng.choice(["none", "reverse", "sort_opposite", "sort_by_head2", "window_order_by"])
    agg = rng.choice(["min", "max", "arg_min", "arg_max"])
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


def applies(p):
    if p["sorted"] == "none" or p["reorder"] == "none":
        return False
    if p["dtype"] == "float" and p["agg"] in ("max", "arg_max"):
        return False
    groups = {}
    for g, x in zip(p["g"], p["x"]):
        groups.setdefault(g, []).append(x)
    return any(len(vals) >= 2 and min(vals) != max(vals) for vals in groups.values())


def workaround(p):
    import polars as pl

    dtype_map = {"int": pl.Int64, "float": pl.Float64, "str": pl.String, "bool": pl.Boolean}
    dt = dtype_map[p["dtype"]]
    df = pl.DataFrame({"g": p["g"], "x": p["x"]}, schema={"g": pl.Int64, "x": dt})
    if p["sorted"] == "asc":
        df = df.with_columns(pl.col("x").set_sorted(descending=False))
    elif p["sorted"] == "desc":
        df = df.with_columns(pl.col("x").set_sorted(descending=True))

    df = df.with_columns(pl.Series("x", df["x"].to_list(), dtype=df.schema["x"]))

    agg_name = p["agg"]
    reorder = p["reorder"]
    if reorder == "window_order_by":
        order = pl.int_range(pl.len(), 0, -1)
        expr = getattr(pl.col("x"), agg_name)().over("g", order_by=order)
        return df.select(expr.alias("x"))["x"].to_list()

    e = pl.col("x")
    if reorder == "reverse":
        e = e.reverse()
    elif reorder == "sort_opposite":
        e = e.sort(descending=(p["sorted"] != "desc"))
    elif reorder == "sort_by_head2":
        e = e.sort_by("x", descending=(p["sorted"] != "desc")).head(2)
    return df.group_by("g", maintain_order=True).agg(getattr(e, agg_name)()).sort("g")["x"].to_list()
