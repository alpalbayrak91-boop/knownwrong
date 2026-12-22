"""polars: predicate pushdown past unique(keep='first'/'last') returns rows that should vanish."""


def cases():
    # Each row is (key, timestamp, active). In every trigger case, the first/last
    # row fails the filter but another row for that key passes it.
    return [
        (
            "keep last: last row inactive, earlier rows active",
            True,
            {
                "rows": [("a", 1, True), ("a", 2, True), ("a", 3, False)],
                "keep": "last",
                "column": "active",
                "value": True,
            },
        ),
        (
            "keep last: last row active, earlier row inactive",
            True,
            {
                "rows": [("a", 1, True), ("a", 2, False), ("a", 3, True)],
                "keep": "last",
                "column": "active",
                "value": False,
            },
        ),
        (
            "keep first: first row inactive, later rows active",
            True,
            {
                "rows": [("a", 1, False), ("a", 2, True), ("a", 3, True)],
                "keep": "first",
                "column": "active",
                "value": True,
            },
        ),
        (
            "keep first: first row active, later rows inactive",
            True,
            {
                "rows": [("a", 1, True), ("a", 2, False), ("a", 3, False)],
                "keep": "first",
                "column": "active",
                "value": False,
            },
        ),
        # Near misses: the selected row passes the filter, so filtering before
        # unique cannot change the selected row.
        (
            "keep last: selected last row passes the filter",
            False,
            {
                "rows": [("a", 1, False), ("a", 2, True), ("a", 3, True)],
                "keep": "last",
                "column": "active",
                "value": True,
            },
        ),
        (
            "keep first: selected first row passes the filter",
            False,
            {
                "rows": [("a", 1, True), ("a", 2, False), ("a", 3, True)],
                "keep": "first",
                "column": "active",
                "value": True,
            },
        ),
        # Filtering on the subset key itself commutes with unique.
        (
            "keep last: filter is on the subset key",
            False,
            {
                "rows": [
                    ("a", 1, True),
                    ("b", 2, False),
                    ("a", 3, False),
                    ("b", 4, True),
                ],
                "keep": "last",
                "column": "key",
                "value": "a",
            },
        ),
    ]


def expected(p):
    # Documented rule: keep="last" keeps the last row for each subset group,
    # and keep="first" keeps the first. Since filter follows unique in the
    # query, select from ALL timestamp-sorted rows first, then filter.
    chosen = {}
    for row in sorted(p["rows"], key=lambda r: r[1]):
        if p["keep"] == "first":
            chosen.setdefault(row[0], row)
        else:
            chosen[row[0]] = row

    column_index = {"key": 0, "ts": 1, "active": 2}
    result = []
    for key in sorted(chosen):
        row = chosen[key]
        if row[column_index[p["column"]]] == p["value"]:
            result.append([row[0], row[1]])
    return result


def observed(p):
    import polars as pl

    frame = pl.DataFrame(
        {
            "key": [r[0] for r in p["rows"]],
            "ts": [r[1] for r in p["rows"]],
            "active": [r[2] for r in p["rows"]],
        }
    )
    query = (
        frame.lazy()
        .sort("ts")
        .unique(subset=["key"], keep=p["keep"])
        .filter(pl.col(p["column"]) == p["value"])
    )
    result = query.collect().sort("key")
    return [
        [key, ts]
        for key, ts in zip(result["key"].to_list(), result["ts"].to_list())
    ]
