"""polars Expr.over(order_by=...) misaligns group-to-rows window results when the group key is marked sorted."""


def cases():
    return [
        ("sorted g, cum_sum over(g, order_by=t)", True,
         {"op": "cum_sum", "g": [1, 1, 1, 1], "t": [4, 3, 2, 1], "x": [10, 20, 30, 40], "sorted": True}),
        ("sorted g, cum_prod over(g, order_by=t)", True,
         {"op": "cum_prod", "g": [1, 1, 1, 1], "t": [4, 3, 2, 1], "x": [2, 3, 4, 5], "sorted": True}),
        ("sorted g, shift over(g, order_by=t)", True,
         {"op": "shift", "g": [1, 1, 2, 2], "t": [2, 1, 4, 3], "x": [5, 7, 11, 13], "sorted": True}),
        ("sorted g, rank over(g, order_by=t)", True,
         {"op": "rank", "g": [1, 1, 1], "t": [3, 1, 2], "x": [10, 30, 20], "sorted": True}),
        ("unsorted g, cum_sum over(g, order_by=t)", False,
         {"op": "cum_sum", "g": [1, 1, 1, 1], "t": [4, 3, 2, 1], "x": [10, 20, 30, 40], "sorted": False}),
        ("sorted g, order_by already matches row order", False,
         {"op": "cum_sum", "g": [1, 1, 2, 2], "t": [1, 2, 3, 4], "x": [5, 7, 11, 13], "sorted": True}),
        ("sorted g, single row per group", False,
         {"op": "cum_sum", "g": [1, 2, 3], "t": [3, 1, 2], "x": [1, 2, 4], "sorted": True}),
        ("sorted g, scalar aggregation sum over(g, order_by=t)", False,
         {"op": "sum", "g": [1, 1, 1], "t": [3, 1, 2], "x": [1, 2, 4], "sorted": True}),
    ]


def observed(p):
    import polars as pl

    df = pl.DataFrame({"g": p["g"], "t": p["t"], "x": p["x"]})
    if p["sorted"]:
        df = df.set_sorted("g")
    e = pl.col("x")
    op = p["op"]
    if op == "cum_sum":
        e = e.cum_sum()
    elif op == "cum_prod":
        e = e.cum_prod()
    elif op == "shift":
        e = e.shift(1)
    elif op == "diff":
        e = e.diff()
    elif op == "rank":
        e = e.rank()
    elif op == "sum":
        e = e.sum()
    out = df.select(e.over("g", order_by="t"))["x"].to_list()
    return [None if v is None else (float(v) if op == "rank" else int(v)) for v in out]


def expected(p):
    g, t, x, op = p["g"], p["t"], p["x"], p["op"]
    result = [None] * len(x)
    for key in sorted(set(g)):
        rows = [i for i in range(len(x)) if g[i] == key]
        rows.sort(key=lambda i: t[i])
        vals = [x[i] for i in rows]
        if op == "cum_sum":
            acc = 0
            out = []
            for v in vals:
                acc += v
                out.append(acc)
        elif op == "cum_prod":
            acc = 1
            out = []
            for v in vals:
                acc *= v
                out.append(acc)
        elif op == "shift":
            out = [None] + vals[:-1]
        elif op == "diff":
            out = [None] + [b - a for a, b in zip(vals, vals[1:])]
        elif op == "rank":
            svals = sorted(vals)
            out = [float(svals.index(v) + 1 + (svals.count(v) - 1) / 2) for v in vals]
        else:
            total = sum(vals)
            out = [total] * len(vals)
        for i, val in zip(rows, out):
            result[i] = val
    return result
