"""polars SQL COUNT(col) OVER (ORDER BY ...) returns 1 instead of a running count."""


def cases():
    return [
        ("descending window, input in ascending order", True,
         {"sales": [10, 20, 30, 40], "window": "DESC"}),
        ("ascending window, shuffled input", True,
         {"sales": [30, 10, 40, 20], "window": "ASC"}),
        ("descending window, five shuffled rows", True,
         {"sales": [5, 1, 4, 2, 3], "window": "DESC"}),
        ("same values, but PARTITION BY instead of ORDER BY", False,
         {"sales": [10, 20, 30, 40], "window": "PARTITION"}),
        ("partitioned count with one duplicate value", False,
         {"sales": [30, 10, 30, 20], "window": "PARTITION"}),
        ("partitioned count with two duplicate groups", False,
         {"sales": [5, 1, 5, 2, 1], "window": "PARTITION"}),
    ]


def observed(p):
    import polars as pl

    ctx = pl.SQLContext()
    ctx.register("df", pl.DataFrame({"Sales": p["sales"]}))
    if p["window"] == "PARTITION":
        window = "PARTITION BY Sales"
    else:
        window = "ORDER BY Sales " + p["window"]
    query = "SELECT Sales, COUNT(Sales) OVER (" + window + ") AS w FROM df"
    out = ctx.execute(query).collect()
    return [int(v) for v in out["w"].to_list()]


def expected(p):
    sales = p["sales"]

    if p["window"] == "PARTITION":
        # With PARTITION BY and no ORDER BY, the frame is the whole partition.
        # COUNT(Sales) counts non-NULL values; all values here are non-NULL.
        return [sum(other == value for other in sales) for value in sales]

    # SQL's default ordered frame is "RANGE BETWEEN UNBOUNDED PRECEDING AND
    # CURRENT ROW", where CURRENT ROW includes peers. The trigger keys are
    # distinct, so the count is the number of keys up to this one in the
    # requested order. OVER does not itself reorder the SELECT output.
    if p["window"] == "ASC":
        return [sum(other <= value for other in sales) for value in sales]
    return [sum(other >= value for other in sales) for value in sales]
