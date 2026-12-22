"""pivot ignores secondary by= columns in custom top_k_by/bottom_k_by/sort_by aggregations."""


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
    return [
        ("top_k_by must select the greatest weight", True,
         {"rows": rows_1970, "agg": "top_k_by", "by": "weight"}),
        ("bottom_k_by must select the smallest weight", True,
         {"rows": rows_1970, "agg": "bottom_k_by", "by": "weight"}),
        ("sort_by descending must select the greatest weight", True,
         {"rows": rows_1971, "agg": "sort_by", "by": "weight"}),
        # Near misses: these equivalent one-column aggregations have no
        # secondary column reference that pivot could ignore.
        ("top_k orders the values themselves", False,
         {"rows": rows_1970, "agg": "top_k", "by": None}),
        ("bottom_k orders the values themselves", False,
         {"rows": rows_1970, "agg": "bottom_k", "by": None}),
        ("sort orders the values themselves", False,
         {"rows": rows_1971, "agg": "sort", "by": None}),
    ]


def observed(p):
    import polars as pl

    # Build the frame from a dict of columns: the oldest constructor signature
    # (no schema=, no orient=) and it keeps each column's dtype intact.
    cols = list(zip(*p["rows"]))
    df = pl.DataFrame(
        {"year": cols[0], "origin": cols[1], "name": cols[2], "weight": cols[3]}
    )
    element = pl.element()
    if p["agg"] == "top_k_by":
        expr = element.top_k_by(by=p["by"], k=1).first()
    elif p["agg"] == "bottom_k_by":
        expr = element.bottom_k_by(by=p["by"], k=1).first()
    elif p["agg"] == "sort_by":
        expr = element.sort_by(by=p["by"], descending=True).first()
    elif p["agg"] == "top_k":
        expr = element.top_k(k=1).first()
    elif p["agg"] == "bottom_k":
        expr = element.bottom_k(k=1).first()
    else:
        expr = element.sort(descending=True).first()

    out = df.pivot(
        on="origin",
        index="year",
        values="name",
        aggregate_function=expr,
        sort_columns=True,
    )
    return [out["EU"].to_list(), out["JP"].to_list()]


def expected(p):
    # Documented rule: top_k_by returns "the `k` largest elements, ordered by
    # the corresponding values in `by`"; bottom_k_by analogously uses the
    # smallest elements. With k=1 and first(), the cell is therefore the name
    # on the group's maximum/minimum weight row. Descending sort_by also puts
    # the maximum weight first. The near misses order the names themselves.
    groups = {}
    for row in p["rows"]:
        groups.setdefault((row[0], row[1]), []).append(row)

    key = 2 if p["by"] is None else 3  # name, or the secondary weight column
    descending = p["agg"] in ("top_k_by", "sort_by", "top_k", "sort")

    def pick(rows):
        ordered = sorted(rows, key=lambda row: row[key], reverse=descending)
        return ordered[0][2]

    years = sorted({row[0] for row in p["rows"]})
    return [
        [pick(groups[(year, origin)]) for year in years]
        for origin in ("EU", "JP")
    ]
