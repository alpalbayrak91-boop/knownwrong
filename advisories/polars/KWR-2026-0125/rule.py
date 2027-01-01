"""Condition and workaround for KWR-2026-0125."""


def _slice_one(v, op, offset, length):
    if op == "slice":
        start = len(v) + offset if offset < 0 else offset
        if start < 0:
            if length is None:
                return v
            end = start + length
            return "" if end <= 0 else v[:end]
        if length is None:
            return v[start:]
        return v[start:start + length]
    if op == "tail":
        if length <= 0:
            return ""
        return v[-length:]
    return v[:length]


def _transform(p):
    vals = list(p["values"])
    sort_input = p.get("sort_input", "asc")
    if sort_input == "asc":
        vals.sort()
    elif sort_input == "desc":
        vals.sort(reverse=True)
    return [_slice_one(v, p["op"], p["offset"], p["length"]) for v in vals]


def sample(rng):
    mode = rng.choice(["ascii", "ascii", "unicode", "same_boundary", "edge_len"])
    if mode == "unicode":
        alphabet = ["a", "b", "c", "é", "ö", "ü", "α", "β"]
        n = rng.choice([2, 3, 4, 5, 6])
        values = ["".join(rng.choice(alphabet) for _ in range(rng.randint(2, 5))) for _ in range(n)]
    elif mode == "same_boundary":
        n = rng.randint(4, 7)
        values = ["aa", "dz"] + [rng.choice(["bx", "by", "bz", "ca", "cb", "cc"]) for _ in range(n - 2)]
    elif mode == "edge_len":
        n = rng.choice([0, 1, 2, 3, 4, 5])
        values = ["".join(rng.choice("abcde") for _ in range(rng.choice([0, 1, 2, 4, 7]))) for _ in range(n)]
    else:
        alphabet = "abcde"
        n = rng.choice([2, 3, 4, 5, 6])
        values = ["".join(rng.choice(alphabet) for _ in range(rng.randint(2, 5))) for _ in range(n)]

    sort_input = rng.choice(["asc", "asc", "desc", "desc", "none"])
    op = rng.choice(["slice", "slice", "tail", "tail", "head"])
    if op == "slice":
        offset = rng.choice([-3, -2, -1, 0, 1, 2, 3])
        length = rng.choice([None, None, 1, 2, 3, 6])
    else:
        offset = None
        length = rng.choice([0, 1, 2, 3, 5])
    agg = rng.choice(["min", "max", "sort", "arg_sort", "arg_min", "arg_max", "is_sorted"])
    return {
        "values": values,
        "op": op,
        "offset": offset,
        "length": length,
        "agg": agg,
        "sort_input": sort_input,
    }


def applies(p):
    sort_input = p.get("sort_input", "asc")
    if sort_input not in ("asc", "desc"):
        return False
    op = p["op"]
    if op == "head":
        return False
    if op == "slice" and p["offset"] == 0:
        return False
    out = _transform(p)
    if len(out) < 2:
        return False
    agg = p["agg"]
    if agg in ("min", "arg_min"):
        stale = out[0] if sort_input == "asc" else out[-1]
        return stale != min(out)
    if agg in ("max", "arg_max"):
        stale = out[-1] if sort_input == "asc" else out[0]
        return stale != max(out)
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
    if sort_input == "asc":
        return out != sorted(out)
    return list(reversed(out)) != sorted(out)


def workaround(p):
    import polars as pl

    s = pl.Series("a", p["values"], dtype=pl.String)
    sort_input = p.get("sort_input", "asc")
    if sort_input == "asc":
        s = s.sort(descending=False)
    elif sort_input == "desc":
        s = s.sort(descending=True)

    if p["op"] == "slice":
        if p["length"] is None:
            s = s.str.slice(p["offset"])
        else:
            s = s.str.slice(p["offset"], p["length"])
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
