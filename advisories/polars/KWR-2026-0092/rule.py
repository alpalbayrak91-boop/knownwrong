import random


def sample(rng: random.Random):
    api = rng.choice(["df_sort", "df_sort", "lf_sort", "expr_sort_by", "series_sort"])
    ordering = rng.choice(["lexical", "physical", "enum"])
    method = rng.choice(["slice", "tail", "head", "filter"])
    by = rng.choice(["x", "x", "y_x", "y"])
    sort = rng.random() < 0.85
    descending = rng.choice([False, True])
    nulls_last = rng.choice([False, True])
    base = [rng.choice(["alpha", "beta", "gamma", "delta", "eps", "zeta"]) for _ in range(rng.randint(2, 4))]
    if rng.random() < 0.2:
        base[rng.randrange(len(base))] = None
    if all(v is None for v in base):
        base[0] = "alpha"
    offset = rng.randrange(len(base))
    if method in ("slice", "tail") and rng.random() < 0.45:
        offset = len(base) - 1
    if method == "filter" and base[offset] is None:
        offset = next(i for i, v in enumerate(base) if v is not None)
    return {
        "api": api,
        "method": method,
        "values": base,
        "offset": offset,
        "sort": sort,
        "by": by,
        "ordering": ordering,
        "descending": descending,
        "nulls_last": nulls_last,
    }


def applies(p):
    if not p["sort"] or p["ordering"] == "enum":
        return False
    api = p["api"]
    if api == "series_sort":
        return False
    if api in ("df_sort", "lf_sort") and p["by"] == "y" and not p["descending"]:
        return False
    values = p["values"]
    method, offset = p["method"], p["offset"]
    if method == "head":
        remaining = values[:1]
    elif method == "filter":
        target = values[offset]
        remaining = [v for v in values if v == target]
    else:
        remaining = values[offset:]
    if len(remaining) != 1 or remaining[0] is None:
        return False
    first_seen = {}
    for v in values:
        if v is not None and v not in first_seen:
            first_seen[v] = len(first_seen)
    return first_seen[remaining[0]] > 0


def workaround(p):
    import polars as pl

    values = p["values"]
    if p["ordering"] == "enum":
        cats = list(dict.fromkeys(v for v in values if v is not None))
        dtype = pl.Enum(cats)
    else:
        dtype = pl.Categorical(p["ordering"])
    df = pl.DataFrame({"x": pl.Series("x", values, dtype=dtype), "y": list(range(len(values)))})
    df = df.with_columns(pl.col("x").to_physical().alias("x_code"))
    orig_codes = {v: int(c) for v, c in zip(values, df["x_code"].to_list()) if v is not None}

    method, offset = p["method"], p["offset"]
    if method == "slice":
        sub = df.slice(offset)
    elif method == "tail":
        sub = df.tail(len(values) - offset)
    elif method == "head":
        sub = df.head(1)
    else:
        sub = df.filter(pl.col("x") == values[offset])

    api = p["api"]
    if api == "expr_sort_by":
        if p["sort"]:
            sub = sub.select(
                pl.col("x").sort_by("y", descending=p["descending"], nulls_last=p["nulls_last"]),
                pl.col("x_code").sort_by("y", descending=p["descending"], nulls_last=p["nulls_last"]),
            )
    elif api == "lf_sort":
        lf = sub.lazy()
        if p["sort"]:
            keys = ["x"] if p["by"] == "x" else ["y", "x"] if p["by"] == "y_x" else ["y"]
            lf = lf.sort(keys, descending=p["descending"], nulls_last=p["nulls_last"])
        sub = lf.collect()
    elif p["sort"]:
        keys = ["x"] if p["by"] == "x" else ["y", "x"] if p["by"] == "y_x" else ["y"]
        sub = sub.sort(keys, descending=p["descending"], nulls_last=p["nulls_last"])

    out_vals = sub["x"].to_list()
    out_codes = sub["x_code"].to_list()
    return [None if v is None else int(c) - orig_codes[v] for v, c in zip(out_vals, out_codes)]
