"""polars: slice operations after LazyFrame.group_by().map_groups() are ignored by slice pushdown."""


def _slice_bounds(total, offset, length):
    if offset >= 0:
        start = min(total, offset)
        end = min(total, offset + length)
    else:
        raw = total + offset
        if raw < 0:
            start = 0
            end = min(total, max(0, length + raw))
        else:
            start = raw
            end = min(total, raw + length)
    return start, max(start, end)


def cases():
    return [
        ("head(1) after map_groups, 5 groups", True,
         {"size": 5, "op": "head", "n": 1, "offset": 0, "maintain_order": True, "slice_pushdown": True}),
        ("head(3) after map_groups, 5 groups", True,
         {"size": 5, "op": "head", "n": 3, "offset": 0, "maintain_order": True, "slice_pushdown": True}),
        ("tail(2) after map_groups, 5 groups", True,
         {"size": 5, "op": "tail", "n": 2, "offset": 0, "maintain_order": True, "slice_pushdown": True}),
        ("slice(1, 2) after map_groups, 5 groups", True,
         {"size": 5, "op": "slice", "n": 2, "offset": 1, "maintain_order": True, "slice_pushdown": True}),
        ("slice(-6, 3) negative overshoot, 5 groups", True,
         {"size": 5, "op": "slice", "n": 3, "offset": -6, "maintain_order": True, "slice_pushdown": True}),
        ("first() after map_groups, 5 groups", True,
         {"size": 5, "op": "first", "n": 1, "offset": 0, "maintain_order": True, "slice_pushdown": True}),
        ("head(5), exactly the group count", False,
         {"size": 5, "op": "head", "n": 5, "offset": 0, "maintain_order": True, "slice_pushdown": True}),
        ("head(6), more than the group count", False,
         {"size": 5, "op": "head", "n": 6, "offset": 0, "maintain_order": True, "slice_pushdown": True}),
        ("head(3) with slice_pushdown=False", False,
         {"size": 5, "op": "head", "n": 3, "offset": 0, "maintain_order": True, "slice_pushdown": False}),
    ]


def _apply_op(lf, p):
    op = p["op"]
    if op == "head":
        return lf.head(p["n"])
    if op == "limit":
        return lf.limit(p["n"])
    if op == "tail":
        return lf.tail(p["n"])
    if op == "slice":
        return lf.slice(p["offset"], p["n"])
    if op == "first":
        return lf.first()
    return lf.last()


def observed(p):
    import polars as pl

    size = p["size"]
    schema = {"a": pl.Float64, "b": pl.Float64}
    lf = pl.LazyFrame(
        data={
            "a": [float(i) for i in range(1, size + 1)],
            "b": [100.0 - 10.0 * i for i in range(1, size + 1)],
        },
        schema=schema,
    )
    query = _apply_op(
        lf.group_by("a", maintain_order=p["maintain_order"]).map_groups(lambda df: df * 2.0, schema=schema),
        p,
    )
    out = query.collect(slice_pushdown=p["slice_pushdown"])
    vals = [float(value) for value in out.get_column("a").to_list()]
    return vals if p["maintain_order"] else len(vals)


def expected(p):
    keys = [2.0 * key for key in range(1, p["size"] + 1)]
    op = p["op"]
    if op in ("head", "limit"):
        res = keys[: p["n"]]
    elif op == "tail":
        res = keys[-p["n"] :] if p["n"] > 0 else []
    elif op == "slice":
        start, end = _slice_bounds(len(keys), p["offset"], p["n"])
        res = keys[start:end]
    elif op == "first":
        res = keys[:1]
    else:
        res = keys[-1:]
    return res if p["maintain_order"] else len(res)
