import random


def sample(rng: random.Random):
    agg = rng.choice(["first", "sum", "mean", "min", "max"])
    length = rng.choice([0, 1, 1, 2, 3])
    use_sort_by = rng.choice([True, False])
    maintain_order = rng.choice([True, False])
    n = rng.randint(3, 6)
    g = rng.choice([2, 3])
    ids = [rng.randint(1, g) for _ in range(n)]
    if agg == "first" and rng.random() < 0.5:
        names = [chr(65 + i) for i in range(n)]
    else:
        names = [10 * (i + 1) for i in range(n)]
    values = rng.sample(range(1, 100), n)
    offset = rng.choice([0, 1, 2, -1, -2])

    if _would_oob(ids, values, offset, length, use_sort_by):
        offset = 0
    if offset < 0:
        _, groups = _group_indices(ids, values, use_sort_by)
        if any(len(idxs) + offset < 0 for idxs in groups.values()):
            offset = 0

    return {
        "ids": ids,
        "names": names,
        "values": values,
        "offset": offset,
        "length": length,
        "agg": agg,
        "use_sort_by": use_sort_by,
        "maintain_order": maintain_order,
    }


def _group_indices(ids, values, use_sort_by):
    groups = {}
    order = []
    for i, key in enumerate(ids):
        if key not in groups:
            groups[key] = []
            order.append(key)
        groups[key].append(i)
    if use_sort_by:
        for key in order:
            groups[key].sort(key=lambda i: values[i])
    return order, groups


def _would_oob(ids, values, offset, length, use_sort_by):
    n = len(ids)
    order, groups = _group_indices(ids, values, use_sort_by)
    for key in order:
        idxs = groups[key]
        first = idxs[0]
        start = offset if offset >= 0 else max(len(idxs) + offset, 0)
        if start > 0 and start < len(idxs) and length > 0 and first + start >= n:
            return True
    return False


def applies(p):
    order, groups = _group_indices(p["ids"], p["values"], p.get("use_sort_by", True))
    offset = p["offset"]
    length = p.get("length", 1)
    agg = p.get("agg", "first")
    if length == 0:
        return False
    for key in order:
        idxs = groups[key]
        first = idxs[0]
        start = offset if offset >= 0 else max(len(idxs) + offset, 0)
        if start > 0 and start < len(idxs) and first + start != idxs[start]:
            actual_len = min(length, len(idxs) - start)
            if agg == "first" or actual_len == 1:
                return True
    return False


def workaround(p):
    import polars as pl
    df = pl.DataFrame({"id": p["ids"], "name": p["names"], "value": p["values"]})
    expr = pl.col("name")
    if p.get("use_sort_by", True):
        expr = expr.sort_by("value")
    out = df.group_by("id", maintain_order=p.get("maintain_order", True)).agg(x=expr)
    if not p.get("maintain_order", True):
        out = out.sort("id")
    agg = p.get("agg", "first")
    offset = p["offset"]
    length = p.get("length", 1)
    result = []
    for ordered in out["x"].to_list():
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
