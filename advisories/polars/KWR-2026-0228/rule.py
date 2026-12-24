import random

NAMES = ["alpha", "bravo", "charlie", "delta", "echo", "foxtrot", "golf", "hotel"]


def sample(rng: random.Random):
    agg = rng.choice([
        "top_k_by", "bottom_k_by", "sort_by",
        "filter_col", "arith_col", "direct_col",
        "top_k", "bottom_k", "sort", "sum",
    ])
    years = rng.choice([[1970], [1970, 1971]])
    rows = []
    if agg in ("filter_col", "arith_col", "direct_col", "sum"):
        threshold = rng.choice([25, 2000, 3000])
        for yr in years:
            for orig in ("EU", "JP"):
                k = rng.choice([1, 2, 4, 6])
                vals = rng.sample([10, 20, 30, 40, 50, 60], k)
                wts = rng.sample([1100, 1400, 1700, 2300, 2600, 2900], k)
                for v, w in zip(vals, wts):
                    rows.append([yr, orig, v, w])
        by = "weight" if agg != "sum" else None
        return {"rows": rows, "agg": agg, "by": by, "threshold": threshold}

    for yr in years:
        for orig in ("EU", "JP"):
            k = rng.choice([1, 2, 4, 6])
            ns = rng.sample(NAMES, k)
            wts = rng.sample([1100, 1400, 1700, 2300, 2600, 2900], k)
            for n, w in zip(ns, wts):
                rows.append([yr, orig, n, w])
    by = "weight" if agg in ("top_k_by", "bottom_k_by", "sort_by") else None
    return {"rows": rows, "agg": agg, "by": by}


def applies(p):
    return p["by"] is not None


def workaround(p):
    import polars as pl

    cols = list(zip(*p["rows"]))
    df = pl.DataFrame(
        {"year": cols[0], "origin": cols[1], "name": cols[2], "weight": cols[3]}
    )
    agg = p["agg"]
    if agg == "top_k_by":
        expr = pl.col("name").top_k_by(by=p["by"], k=1).first()
    elif agg == "bottom_k_by":
        expr = pl.col("name").bottom_k_by(by=p["by"], k=1).first()
    elif agg == "sort_by":
        expr = pl.col("name").sort_by(by=p["by"], descending=True).first()
    elif agg == "filter_col":
        expr = pl.col("name").filter(pl.col(p["by"]) > p["threshold"]).sum()
    elif agg == "arith_col":
        expr = (pl.col("name") * pl.col(p["by"])).sum()
    elif agg == "direct_col":
        expr = pl.col(p["by"]).sum()
    elif agg == "top_k":
        expr = pl.col("name").top_k(k=1).first()
    elif agg == "bottom_k":
        expr = pl.col("name").bottom_k(k=1).first()
    elif agg == "sort":
        expr = pl.col("name").sort(descending=True).first()
    else:
        expr = pl.col("name").sum()

    out = (
        df.group_by("year", "origin")
        .agg(expr.alias("name"))
        .pivot(on="origin", index="year", values="name", sort_columns=True)
        .sort("year")
    )
    return [out["EU"].to_list(), out["JP"].to_list()]
