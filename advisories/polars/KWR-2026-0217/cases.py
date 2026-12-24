"""polars: scalar reductions after an empty slice or filter return a one-row frame's value."""


def cases():
    return [
        ("1-row group_by empty slice first", True,
         {"ctx": "group_by", "mode": "slice", "op": "first", "keys": [1], "values": [456], "offset": 1, "length": 2, "threshold": 0}),
        ("1-row group_by empty slice min", True,
         {"ctx": "group_by", "mode": "slice", "op": "min", "keys": [1], "values": [456], "offset": 0, "length": 0, "threshold": 0}),
        ("1-row group_by empty filter mean", True,
         {"ctx": "group_by", "mode": "filter", "op": "mean", "keys": [1], "values": [456], "offset": 0, "length": 1, "threshold": 1000}),
        ("1-row over empty slice last", True,
         {"ctx": "over", "mode": "slice", "op": "last", "keys": [1], "values": [-7], "offset": 1, "length": 2, "threshold": 0}),
        ("1-row group_by non-empty slice first", False,
         {"ctx": "group_by", "mode": "slice", "op": "first", "keys": [1], "values": [456], "offset": 0, "length": 2, "threshold": 0}),
        ("1-row group_by empty slice sum", False,
         {"ctx": "group_by", "mode": "slice", "op": "sum", "keys": [1], "values": [456], "offset": 1, "length": 2, "threshold": 0}),
        ("2-row group_by empty slice first", False,
         {"ctx": "group_by", "mode": "slice", "op": "first", "keys": [1, 1], "values": [10, 20], "offset": 2, "length": 2, "threshold": 0}),
        ("two 1-row groups empty slice first", False,
         {"ctx": "group_by", "mode": "slice", "op": "first", "keys": [1, 2], "values": [10, 20], "offset": 1, "length": 2, "threshold": 0}),
    ]


def _slice_polars(vals, offset, length):
    n = len(vals)
    start = n + offset if offset < 0 else offset
    end = start + length
    start = max(0, start)
    end = min(n, end)
    if end <= start:
        return []
    return vals[start:end]


def observed(p):
    import polars as pl

    df = pl.DataFrame({
        "key": p["keys"],
        "value": pl.Series(p["values"], dtype=pl.Int64),
    })
    e = pl.col("value")
    if p["mode"] == "slice":
        e = e.slice(p["offset"], p["length"])
    else:
        e = e.filter(pl.col("value") > p["threshold"])
    e = getattr(e, p["op"])()
    if p["ctx"] == "over":
        res = df.select(e.over("key"))["value"].to_list()
    else:
        res = df.group_by("key").agg(e).sort("key")["value"].to_list()
    if p["op"] in ("mean", "median"):
        return [None if v is None else float(v) for v in res]
    return [None if v is None else int(v) for v in res]


def expected(p):
    groups = {}
    for k, v in zip(p["keys"], p["values"]):
        groups.setdefault(k, []).append(v)

    agg = {}
    op = p["op"]
    for k, vals in groups.items():
        if p["mode"] == "slice":
            sub = _slice_polars(vals, p["offset"], p["length"])
        else:
            sub = [v for v in vals if v is not None and v > p["threshold"]]
        non_null = [v for v in sub if v is not None]
        if op == "sum":
            agg[k] = sum(non_null)
        elif not sub:
            agg[k] = None
        elif op == "first":
            agg[k] = sub[0]
        elif op == "last":
            agg[k] = sub[-1]
        elif not non_null:
            agg[k] = None
        elif op == "min":
            agg[k] = min(non_null)
        elif op == "max":
            agg[k] = max(non_null)
        elif op == "mean":
            agg[k] = float(sum(non_null) / len(non_null))
        elif op == "median":
            s = sorted(non_null)
            m = len(s) // 2
            agg[k] = float(s[m] if len(s) % 2 else (s[m - 1] + s[m]) / 2)

    if p["ctx"] == "over":
        return [agg[k] for k in p["keys"]]
    return [agg[k] for k in sorted(groups)]
