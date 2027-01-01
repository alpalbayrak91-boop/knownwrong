def _slice_one(v, op, offset, length):
    if op == "slice":
        start = len(v) + offset if offset < 0 else offset
        if start < 0:
            if length is None:
                return v
            end = start + length
            return "" if end <= 0 else v[:end]
        return v[start:] if length is None else v[start:start + length]
    if op == "tail":
        return "" if length <= 0 else v[-length:]
    return v[:length]


def applies(p):
    sort_input = p.get("sort_input", "asc")
    if sort_input not in ("asc", "desc"):
        return False
    op = p["op"]
    if op not in ("slice", "tail") or (op == "slice" and p["offset"] == 0):
        return False
    vals = sorted(p["values"], reverse=(sort_input == "desc"))
    out = [_slice_one(v, op, p["offset"], p["length"]) for v in vals]
    if len(out) < 2:
        return False
    agg = p["agg"]
    if agg in ("min", "arg_min"):
        return (out[0] if sort_input == "asc" else out[-1]) != min(out)
    if agg in ("max", "arg_max"):
        return (out[-1] if sort_input == "asc" else out[0]) != max(out)
    if agg == "arg_sort":
        if sort_input == "asc":
            stale_idx = list(range(len(out)))
        else:
            stale_idx = []
            i = len(out) - 1
            while i >= 0:
                j = i
                while j > 0 and out[j - 1] == out[i]:
                    j -= 1
                stale_idx.extend(range(j, i + 1))
                i = j - 1
        true_idx = [i for i, _ in sorted(enumerate(out), key=lambda kv: kv[1])]
        return stale_idx != true_idx
    if agg == "is_sorted":
        return out != sorted(out, reverse=(sort_input == "desc"))
    return (out if sort_input == "asc" else list(reversed(out))) != sorted(out)


def workaround(p):
    import polars as pl

    s = pl.Series("a", p["values"], dtype=pl.String)
    sort_input = p.get("sort_input", "asc")
    if sort_input == "asc":
        s = s.sort(descending=False)
    elif sort_input == "desc":
        s = s.sort(descending=True)
    if p["op"] == "slice":
        s = s.str.slice(p["offset"]) if p["length"] is None else s.str.slice(p["offset"], p["length"])
    elif p["op"] == "tail":
        s = s.str.tail(p["length"])
    else:
        s = s.str.head(p["length"])
    s = s.cast(pl.Binary).cast(pl.String)
    agg = p["agg"]
    if agg == "min":
        return s.min()
    if agg == "max":
        return s.max()
    if agg == "arg_min":
        idx = s.arg_min()
        return None if idx is None else s[idx]
    if agg == "arg_max":
        idx = s.arg_max()
        return None if idx is None else s[idx]
    if agg == "arg_sort":
        return [int(i) for i in s.arg_sort().to_list()]
    if agg == "is_sorted":
        return s.is_sorted(descending=(sort_input == "desc"))
    return s.sort().to_list()
