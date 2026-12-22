"""polars: cum_sum().over(order_by=...) assigns results to the wrong rows when the group key is marked sorted."""


def cases():
    return [
        ("sorted g, cum_sum over g order_by t", True,
         {"g": [1, 1, 1, 1], "t": [4, 3, 2, 1], "x": [10, 20, 30, 40], "sorted": True}),
        ("sorted g, two groups, cum_sum order_by t", True,
         {"g": [1, 1, 2, 2], "t": [2, 1, 4, 3], "x": [5, 7, 11, 13], "sorted": True}),
        ("sorted g, cum_sum order_by t ascending", True,
         {"g": [1, 1, 1], "t": [3, 1, 2], "x": [1, 2, 4], "sorted": True}),
        ("unsorted g, cum_sum over g order_by t", False,
         {"g": [1, 1, 1, 1], "t": [4, 3, 2, 1], "x": [10, 20, 30, 40], "sorted": False}),
        ("sorted g, order_by equals row order", False,
         {"g": [1, 1, 2, 2], "t": [1, 2, 3, 4], "x": [5, 7, 11, 13], "sorted": True}),
        ("sorted g, single row per group", False,
         {"g": [1, 2, 3], "t": [3, 1, 2], "x": [1, 2, 4], "sorted": True}),
    ]


def observed(p):
    import polars as pl
    df = pl.DataFrame({"g": p["g"], "t": p["t"], "x": p["x"]})
    if p["sorted"]:
        df = df.set_sorted("g")
    out = df.select(pl.col("x").cum_sum().over("g", order_by="t"))
    return [int(v) for v in out.to_series().to_list()]


def expected(p):
    # over(group, order_by=t) evaluates the window in ascending t order within each group,
    # then places each result back on its original row. cum_sum is a running sum in that order.
    g, t, x = p["g"], p["t"], p["x"]
    result = [0] * len(x)
    for key in sorted(set(g)):
        rows = [i for i in range(len(x)) if g[i] == key]
        rows.sort(key=lambda i: t[i])
        running = 0
        for i in rows:
            running += x[i]
            result[i] = running
    return result
