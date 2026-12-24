"""polars: unique(keep="last", maintain_order=True) followed by a slice returns wrong rows."""


def cases():
    sample = [0, 1, 2, 3, 4, 5, 6, 7, 3, 4, 5, 6, 7, 8, 9, 10]
    return [
        ("tail after unique keep=last", True,
         {"data": sample, "keep": "last", "op": "tail", "n": 5}),
        ("head after unique keep=last", True,
         {"data": sample, "keep": "last", "op": "head", "n": 3}),
        ("slice after unique keep=last", True,
         {"data": [5, 1, 5, 2, 1, 3, 2, 4], "keep": "last", "op": "slice", "offset": 1, "n": 2}),
        ("tail after unique keep=last, no duplicates", True,
         {"data": [0, 1, 2, 3, 4, 5, 6, 7], "keep": "last", "op": "tail", "n": 3}),
        ("tail after unique keep=first", False,
         {"data": sample, "keep": "first", "op": "tail", "n": 5}),
        ("head after unique keep=first", False,
         {"data": sample, "keep": "first", "op": "head", "n": 3}),
        ("unique keep=last without a slice", False,
         {"data": sample, "keep": "last", "op": "none", "n": 0}),
    ]


def _dedup(data, keep):
    if keep == "last":
        last_pos = {}
        for i, value in enumerate(data):
            last_pos[value] = i
        return [data[i] for i in sorted(last_pos.values())]
    seen = set()
    dedup = []
    for value in data:
        if value not in seen:
            seen.add(value)
            dedup.append(value)
    return dedup


def expected(p):
    # Polars documents keep="last" as "Keep the last row" and maintain_order=True
    # as "Keep the same order as the original DataFrame". Thus last-kept rows are
    # ordered by their last occurrences; keep="first" uses first occurrences.
    dedup = _dedup(p["data"], p["keep"])
    op = p["op"]
    if op == "tail":
        n = p["n"]
        return [] if n == 0 else dedup[-n:]
    if op == "head":
        return dedup[:p["n"]]
    if op == "slice":
        offset, n = p["offset"], p["n"]
        if offset < 0:
            offset = max(0, len(dedup) + offset)
        return dedup[offset:offset + n]
    return dedup


def observed(p):
    import polars as pl

    query = pl.LazyFrame({"x": p["data"]}).unique(
        keep=p["keep"], maintain_order=True
    )
    op = p["op"]
    if op == "tail":
        query = query.tail(p["n"])
    elif op == "head":
        query = query.head(p["n"])
    elif op == "slice":
        query = query.slice(p["offset"], p["n"])
    return query.collect()["x"].to_list()
