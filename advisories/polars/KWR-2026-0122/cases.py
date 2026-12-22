"""polars.LazyFrame.join_where evaluates non-elementwise predicates per batch in the in-memory engine."""


def cases():
    return [
        ("a == len, 4 rows", True, {"a": [0, 1, 2, 16], "b": [0, 1, 2, 16], "pred": "len"}),
        ("a == len, 5 rows", True, {"a": [0, 1, 2, 3, 9], "b": [0, 1, 2, 3, 9], "pred": "len"}),
        ("a == len, 6 rows", True, {"a": [0, 1, 2, 3, 4, 36], "b": [0, 1, 2, 3, 4, 36], "pred": "len"}),
        ("a == b, elementwise", False, {"a": [0, 1, 2, 16], "b": [0, 1, 2, 16], "pred": "eq"}),
        ("a < b, elementwise", False, {"a": [0, 1, 2, 16], "b": [0, 1, 2, 16], "pred": "lt"}),
        ("a == len, single row", False, {"a": [1], "b": [1], "pred": "len"}),
    ]


def observed(p):
    import polars as pl

    left = pl.LazyFrame({"a": p["a"]})
    right = pl.LazyFrame({"b": p["b"]})
    if p["pred"] == "len":
        cond = pl.col("a") == pl.len()
    elif p["pred"] == "eq":
        cond = pl.col("a") == pl.col("b")
    else:
        cond = pl.col("a") < pl.col("b")
    out = left.join_where(right, cond).collect(engine="in-memory")
    return sorted([int(a), int(b)] for a, b in zip(out["a"].to_list(), out["b"].to_list()))


def expected(p):
    # join_where is documented as a cross join followed by a filter, so the predicate is
    # evaluated over the full cross product: pl.len() is the total number of rows in the
    # joined frame, i.e. len(a) * len(b).
    n = len(p["a"]) * len(p["b"])
    rows = []
    for a in p["a"]:
        for b in p["b"]:
            if p["pred"] == "len":
                keep = a == n
            elif p["pred"] == "eq":
                keep = a == b
            else:
                keep = a < b
            if keep:
                rows.append([int(a), int(b)])
    return sorted(rows)
