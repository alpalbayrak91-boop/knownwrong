"""slice_groups_idx computes first + offset instead of idx[offset] inside polars group_by."""


def cases():
    return [
        ("sort_by.slice(1, 1).first() leaks next group", True,
         {"ids": [1, 1, 2], "names": ["A", "B", "C"], "values": [31, 21, 32],
          "offset": 1, "length": 1, "agg": "first", "use_sort_by": True, "maintain_order": True}),
        ("non-contiguous slice(1, 1).first() without sort_by", True,
         {"ids": [1, 2, 1, 2], "names": ["A", "X", "B", "Y"], "values": [1, 2, 3, 4],
          "offset": 1, "length": 1, "agg": "first", "use_sort_by": False, "maintain_order": True}),
        ("negative offset sort_by.slice(-1, 1).first()", True,
         {"ids": [1, 1, 2], "names": ["A", "B", "C"], "values": [31, 21, 32],
          "offset": -1, "length": 1, "agg": "first", "use_sort_by": True, "maintain_order": True}),
        ("sort_by.slice(1, 1).sum() on ints", True,
         {"ids": [1, 1, 2], "names": [10, 20, 30], "values": [31, 21, 32],
          "offset": 1, "length": 1, "agg": "sum", "use_sort_by": True, "maintain_order": True}),
        ("sort_by.slice(1, 1).mean() on ints", True,
         {"ids": [1, 1, 2], "names": [10, 20, 30], "values": [31, 21, 32],
          "offset": 1, "length": 1, "agg": "mean", "use_sort_by": True, "maintain_order": True}),
        ("sort_by.slice(1, 1).min() on ints", True,
         {"ids": [1, 1, 2], "names": [10, 20, 30], "values": [31, 21, 32],
          "offset": 1, "length": 1, "agg": "min", "use_sort_by": True, "maintain_order": True}),
        ("sort_by.slice(1, 1).max() on ints", True,
         {"ids": [1, 1, 2], "names": [10, 20, 30], "values": [31, 21, 32],
          "offset": 1, "length": 1, "agg": "max", "use_sort_by": True, "maintain_order": True}),
        ("zero offset with several groups", False,
         {"ids": [1, 1, 2], "names": ["A", "B", "C"], "values": [31, 21, 32],
          "offset": 0, "length": 1, "agg": "first", "use_sort_by": True, "maintain_order": True}),
        ("positive offset but every slice is empty", False,
         {"ids": [1, 1, 2], "names": ["A", "B", "C"], "values": [31, 21, 32],
          "offset": 2, "length": 1, "agg": "first", "use_sort_by": True, "maintain_order": True}),
        ("contiguous groups without sort_by", False,
         {"ids": [1, 1, 2, 2], "names": ["A", "B", "C", "D"], "values": [1, 2, 3, 4],
          "offset": 1, "length": 1, "agg": "first", "use_sort_by": False, "maintain_order": True}),
    ]


def observed(p):
    import polars as pl
    df = pl.DataFrame({"id": p["ids"], "name": p["names"], "value": p["values"]})
    expr = pl.col("name")
    if p.get("use_sort_by", True):
        expr = expr.sort_by("value")
    expr = expr.slice(p["offset"], p.get("length", 1))
    agg = p.get("agg", "first")
    expr = getattr(expr, agg)()
    out = df.group_by("id", maintain_order=p.get("maintain_order", True)).agg(x=expr)
    if not p.get("maintain_order", True):
        out = out.sort("id")
    vals = out["x"].to_list()
    if agg == "mean":
        return [None if v is None else float(v) for v in vals]
    if agg in ("sum", "min", "max") or (p["names"] and isinstance(p["names"][0], int)):
        return [None if v is None else int(v) for v in vals]
    return [None if v is None else str(v) for v in vals]


def expected(p):
    groups = {}
    group_order = []
    for key, name, value in zip(p["ids"], p["names"], p["values"]):
        if key not in groups:
            groups[key] = []
            group_order.append(key)
        groups[key].append((value, name))
    if not p.get("maintain_order", True):
        group_order.sort()

    agg = p.get("agg", "first")
    offset = p["offset"]
    length = p.get("length", 1)
    result = []
    for key in group_order:
        items = groups[key]
        if p.get("use_sort_by", True):
            items = sorted(items, key=lambda t: t[0])
        ordered = [name for _, name in items]
        n = len(ordered)
        if offset < 0:
            raw_start = n + offset
            sliced = ordered[0:max(raw_start + length, 0)] if raw_start < 0 else ordered[raw_start:raw_start + length]
        else:
            sliced = ordered[offset:offset + length]
        if agg == "first":
            result.append(sliced[0] if sliced else None)
        elif agg == "sum":
            result.append(sum(sliced) if sliced else 0)
        elif agg == "mean":
            result.append(sum(sliced) / len(sliced) if sliced else None)
        elif agg == "min":
            result.append(min(sliced) if sliced else None)
        elif agg == "max":
            result.append(max(sliced) if sliced else None)
    return result
