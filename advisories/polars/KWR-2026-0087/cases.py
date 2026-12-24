"""polars#7741: predicate pushdown past unique(keep='first'/'last') returns rows that should vanish."""


def cases():
    return [
        (
            "keep last: last row inactive, earlier rows active",
            True,
            {"rows": [("a", 1, True), ("a", 2, True), ("a", 3, False)], "keep": "last", "column": "active", "value": True, "op": "eq"},
        ),
        (
            "keep last: numeric inequality on ts",
            True,
            {"rows": [("a", 1, True), ("a", 2, False), ("a", 3, True)], "keep": "last", "column": "ts", "value": 3, "op": "lt"},
        ),
        (
            "keep first: first row inactive, later rows active",
            True,
            {"rows": [("a", 1, False), ("a", 2, True), ("a", 3, True)], "keep": "first", "column": "active", "value": True, "op": "eq"},
        ),
        (
            "keep first: maintain_order=False, no sort",
            True,
            {"rows": [("a", 1, True), ("a", 2, False), ("a", 3, False)], "keep": "first", "column": "active", "value": False, "op": "eq", "maintain_order": False},
        ),
        # Near misses
        (
            "keep last: selected last row passes the filter",
            False,
            {"rows": [("a", 1, False), ("a", 2, True), ("a", 3, True)], "keep": "last", "column": "active", "value": True, "op": "eq"},
        ),
        (
            "keep last: filter is on the subset key",
            False,
            {"rows": [("a", 1, True), ("b", 2, False), ("a", 3, False), ("b", 4, True)], "keep": "last", "column": "key", "value": "a", "op": "eq"},
        ),
        (
            "keep last: binary filter on two columns stays local",
            False,
            {"rows": [("a", 1, True), ("a", 2, True), ("a", 3, False)], "keep": "last", "column": "active", "value": True, "op": "binary"},
        ),
    ]


_COL_IDX = {"key": 0, "ts": 1, "active": 2}


def _matches(row, col, val, op):
    if op == "binary":
        return row[2] is True and row[1] < 3
    v = row[_COL_IDX[col]]
    if op == "eq":
        return v == val
    if op == "lt":
        return v < val
    if op == "gt":
        return v > val
    raise ValueError(op)


def _group_key(row, subset):
    return tuple(row[_COL_IDX[c]] for c in subset)


def expected(p):
    rows = sorted(p["rows"], key=lambda r: r[1]) if p.get("pre_sort", True) else list(p["rows"])
    subset = p.get("subset", ["key"])
    keep = p["keep"]
    if keep == "none":
        counts = {}
        for r in rows:
            gk = _group_key(r, subset)
            counts[gk] = counts.get(gk, 0) + 1
        kept = [r for r in rows if counts[_group_key(r, subset)] == 1]
    else:
        chosen = {}
        for r in rows:
            gk = _group_key(r, subset)
            if keep == "first":
                chosen.setdefault(gk, r)
            else:
                chosen[gk] = r
        kept = list(chosen.values())

    col, val, op = p["column"], p["value"], p.get("op", "eq")
    out = [[r[0], r[1]] for r in kept if _matches(r, col, val, op)]
    return sorted(out, key=lambda pair: (pair[0], pair[1]))


def _filter_expr(pl, p):
    col, val, op = p["column"], p["value"], p.get("op", "eq")
    if op == "binary":
        return (pl.col("active") == True) & (pl.col("ts") < 3)  # noqa: E712
    if op == "eq":
        return pl.col(col) == val
    if op == "lt":
        return pl.col(col) < val
    if op == "gt":
        return pl.col(col) > val
    raise ValueError(op)


def observed(p):
    import polars as pl

    frame = pl.DataFrame({
        "key": [r[0] for r in p["rows"]],
        "ts": [r[1] for r in p["rows"]],
        "active": [r[2] for r in p["rows"]],
    })
    lf = frame.lazy()
    if p.get("pre_sort", True):
        lf = lf.sort("ts")
    subset = p.get("subset", ["key"])
    query = (
        lf.unique(subset=subset, keep=p["keep"], maintain_order=p.get("maintain_order", True))
        .filter(_filter_expr(pl, p))
    )
    result = query.collect(streaming=p.get("streaming", False)).sort(["key", "ts"])
    return [[k, t] for k, t in zip(result["key"].to_list(), result["ts"].to_list())]
