"""pivot silently replaces explicit column references in aggregate_function with pl.element()."""


def cases():
    rows_1970 = [
        [1970, "EU", "vw", 1835],
        [1970, "EU", "peugeot", 2672],
        [1970, "JP", "toyota", 2372],
        [1970, "JP", "datsun", 2130],
    ]
    rows_1971 = [
        [1971, "EU", "opel", 2123],
        [1971, "EU", "peugeot", 2074],
        [1971, "JP", "datsun", 2130],
        [1971, "JP", "toyota", 2228],
    ]
    num_rows = [
        [1970, "EU", 10, 1835],
        [1970, "EU", 20, 2672],
        [1970, "JP", 30, 2372],
        [1970, "JP", 40, 2130],
    ]
    return [
        ("top_k_by must select the greatest weight", True,
         {"rows": rows_1970, "agg": "top_k_by", "by": "weight"}),
        ("bottom_k_by must select the smallest weight", True,
         {"rows": rows_1970, "agg": "bottom_k_by", "by": "weight"}),
        ("sort_by descending must select the greatest weight", True,
         {"rows": rows_1971, "agg": "sort_by", "by": "weight"}),
        ("filter referencing pl.col('weight')", True,
         {"rows": num_rows, "agg": "filter_col", "by": "weight", "threshold": 2000}),
        ("weighted sum (pl.element() * pl.col('weight')).sum()", True,
         {"rows": num_rows, "agg": "arith_col", "by": "weight"}),
        ("direct pl.col('weight').sum() inside pivot", True,
         {"rows": num_rows, "agg": "direct_col", "by": "weight"}),
        ("top_k orders the values themselves", False,
         {"rows": rows_1970, "agg": "top_k", "by": None}),
        ("bottom_k orders the values themselves", False,
         {"rows": rows_1970, "agg": "bottom_k", "by": None}),
        ("sort orders the values themselves", False,
         {"rows": rows_1971, "agg": "sort", "by": None}),
        ("sum of pl.element() without external column", False,
         {"rows": num_rows, "agg": "sum", "by": None}),
    ]


def observed(p):
    import polars as pl

    cols = list(zip(*p["rows"]))
    df = pl.DataFrame(
        {"year": cols[0], "origin": cols[1], "name": cols[2], "weight": cols[3]}
    )
    element = pl.element()
    agg = p["agg"]
    if agg == "top_k_by":
        expr = element.top_k_by(by=p["by"], k=1).first()
    elif agg == "bottom_k_by":
        expr = element.bottom_k_by(by=p["by"], k=1).first()
    elif agg == "sort_by":
        expr = element.sort_by(by=p["by"], descending=True).first()
    elif agg == "filter_col":
        expr = element.filter(pl.col(p["by"]) > p["threshold"]).sum()
    elif agg == "arith_col":
        expr = (element * pl.col(p["by"])).sum()
    elif agg == "direct_col":
        expr = pl.col(p["by"]).sum()
    elif agg == "top_k":
        expr = element.top_k(k=1).first()
    elif agg == "bottom_k":
        expr = element.bottom_k(k=1).first()
    elif agg == "sort":
        expr = element.sort(descending=True).first()
    elif agg == "sum":
        expr = element.sum()
    else:
        raise ValueError(agg)

    out = df.pivot(
        on="origin",
        index="year",
        values="name",
        aggregate_function=expr,
        sort_columns=True,
    )
    return [out["EU"].to_list(), out["JP"].to_list()]


def expected(p):
    groups = {}
    for row in p["rows"]:
        groups.setdefault((row[0], row[1]), []).append(row)

    agg = p["agg"]
    years = sorted({row[0] for row in p["rows"]})

    def pick(rows):
        if agg == "filter_col":
            t = p["threshold"]
            return sum(r[2] for r in rows if r[3] > t)
        if agg == "arith_col":
            return sum(r[2] * r[3] for r in rows)
        if agg == "direct_col":
            return sum(r[3] for r in rows)
        if agg == "sum":
            return sum(r[2] for r in rows)
        key = 2 if p["by"] is None else 3
        descending = agg in ("top_k_by", "sort_by", "top_k", "sort")
        ordered = sorted(rows, key=lambda row: row[key], reverse=descending)
        return ordered[0][2]

    return [
        [pick(groups[(year, origin)]) for year in years]
        for origin in ("EU", "JP")
    ]
