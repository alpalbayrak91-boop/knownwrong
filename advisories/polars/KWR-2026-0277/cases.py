"""polars list.eval() and list.agg() read wrong elements from sliced chunks in multi-chunk list columns."""


def cases():
    return [
        ("select eval first, 3-row multi-chunk with sliced chunk", True,
         {"rows": [[10, 11], [20, 21]], "slice_offset": 1, "slice_length": 1, "position": "after", "rechunk": False, "single": False, "seq": False, "method": "eval", "expr": "first"}),
        ("select_seq eval sum, 5-row multi-chunk with 2-row slice", True,
         {"rows": [[10, 11], [20, 21], [30, 31]], "slice_offset": 1, "slice_length": 2, "position": "after", "rechunk": False, "single": False, "seq": True, "method": "eval", "expr": "sum"}),
        ("select_seq agg first, sliced chunk placed before base", True,
         {"rows": [[10, 11], [20, 21], [30, 31]], "slice_offset": 0, "slice_length": 1, "position": "before", "rechunk": False, "single": False, "seq": True, "method": "agg", "expr": "first"}),
        ("select eval first, 5-row multi-chunk uses parallel path", False,
         {"rows": [[10, 11], [20, 21], [30, 31]], "slice_offset": 1, "slice_length": 2, "position": "after", "rechunk": False, "single": False, "seq": False, "method": "eval", "expr": "first"}),
        ("select_seq eval first with rechunk=True", False,
         {"rows": [[10, 11], [20, 21]], "slice_offset": 1, "slice_length": 1, "position": "after", "rechunk": True, "single": False, "seq": True, "method": "eval", "expr": "first"}),
        ("select_seq eval first, single-chunk slice without concat", False,
         {"rows": [[10, 11], [20, 21]], "slice_offset": 1, "slice_length": 1, "position": "after", "rechunk": False, "single": True, "seq": True, "method": "eval", "expr": "first"}),
        ("select_seq eval elementwise add1", False,
         {"rows": [[10, 11], [20, 21]], "slice_offset": 1, "slice_length": 1, "position": "after", "rechunk": False, "single": False, "seq": True, "method": "eval", "expr": "add1"}),
        ("select_seq eval first, zero-offset slice after base", False,
         {"rows": [[10, 11], [20, 21]], "slice_offset": 0, "slice_length": 1, "position": "after", "rechunk": False, "single": False, "seq": True, "method": "eval", "expr": "first"}),
    ]


def _make_expr(name):
    import polars as pl

    e = pl.element()
    if name == "first":
        return e.first()
    if name == "last":
        return e.last()
    if name == "sum":
        return e.sum()
    if name == "max":
        return e.max()
    return e + 1


def observed(p):
    import polars as pl

    df = pl.DataFrame({"list": p["rows"]})
    sl = df.slice(p["slice_offset"], p["slice_length"])
    if p["single"]:
        df = sl
    elif p["position"] == "before":
        df = pl.concat([sl, df], rechunk=p["rechunk"])
    else:
        df = pl.concat([df, sl], rechunk=p["rechunk"])

    expr = _make_expr(p["expr"])
    op = pl.col("list").list.agg(expr) if p["method"] == "agg" else pl.col("list").list.eval(expr)
    sel = df.select_seq if p["seq"] else df.select
    return sel(op)["list"].to_list()


def expected(p):
    start = p["slice_offset"]
    stop = start + p["slice_length"]
    base = [list(r) for r in p["rows"]]
    sl = [list(r) for r in p["rows"][start:stop]]
    if p["single"]:
        rows = sl
    elif p["position"] == "before":
        rows = sl + base
    else:
        rows = base + sl

    name = p["expr"]
    if p["method"] == "agg":
        if name == "first":
            return [r[0] for r in rows]
        if name == "last":
            return [r[-1] for r in rows]
        if name == "sum":
            return [sum(r) for r in rows]
        if name == "max":
            return [max(r) for r in rows]
        return [[v + 1 for v in r] for r in rows]

    if name == "first":
        return [[r[0]] for r in rows]
    if name == "last":
        return [[r[-1]] for r in rows]
    if name == "sum":
        return [[sum(r)] for r in rows]
    if name == "max":
        return [[max(r)] for r in rows]
    return [[v + 1 for v in r] for r in rows]
