"""Non-prefix string slicing leaves a stale sorted flag in polars."""


def cases():
    return [
        ("slice(1) asc then min", True, {"values": ["xb", "ya", "zc"], "op": "slice", "offset": 1, "length": None, "agg": "min", "sort_input": "asc"}),
        ("slice(1) asc then sort", True, {"values": ["xb", "ya", "zc"], "op": "slice", "offset": 1, "length": None, "agg": "sort", "sort_input": "asc"}),
        ("slice(1) desc then min", True, {"values": ["za", "yb", "xc"], "op": "slice", "offset": 1, "length": None, "agg": "min", "sort_input": "desc"}),
        ("slice(-2) asc then max", True, {"values": ["azb", "bya", "cxc"], "op": "slice", "offset": -2, "length": None, "agg": "max", "sort_input": "asc"}),
        ("tail(2) asc then max", True, {"values": ["ab", "abc", "b", "ba"], "op": "tail", "offset": None, "length": 2, "agg": "max", "sort_input": "asc"}),
        ("tail(2) desc then sort", True, {"values": ["ba", "b", "abc", "ab"], "op": "tail", "offset": None, "length": 2, "agg": "sort", "sort_input": "desc"}),
        ("slice(1) asc then is_sorted", True, {"values": ["xb", "ya", "zc"], "op": "slice", "offset": 1, "length": None, "agg": "is_sorted", "sort_input": "asc"}),
        ("slice(1) asc then arg_min", True, {"values": ["xb", "ya", "zc"], "op": "slice", "offset": 1, "length": None, "agg": "arg_min", "sort_input": "asc"}),
        ("slice(0, 1) prefix keeps order", False, {"values": ["xb", "ya", "zc"], "op": "slice", "offset": 0, "length": 1, "agg": "min", "sort_input": "asc"}),
        ("head(1) prefix keeps order", False, {"values": ["ab", "abc", "b", "ba"], "op": "head", "offset": None, "length": 1, "agg": "max", "sort_input": "asc"}),
        ("slice(1) on unsorted input", False, {"values": ["zc", "xb", "ya"], "op": "slice", "offset": 1, "length": None, "agg": "min", "sort_input": "none"}),
    ]


def _sorted_input(values, sort_input):
    if sort_input == "asc":
        return sorted(values)
    if sort_input == "desc":
        return sorted(values, reverse=True)
    return list(values)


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
    vals = _sorted_input(p["values"], p.get("sort_input", "asc"))
    return [_slice_one(v, p["op"], p["offset"], p["length"]) for v in vals]


def expected(p):
    out = _transform(p)
    agg = p["agg"]
    if not out:
        if agg in ("min", "max", "arg_min", "arg_max"):
            return None
        if agg == "is_sorted":
            return True
        return []
    if agg in ("min", "arg_min"):
        return min(out)
    if agg in ("max", "arg_max"):
        return max(out)
    if agg == "arg_sort":
        return [i for i, _ in sorted(enumerate(out), key=lambda kv: kv[1])]
    if agg == "is_sorted":
        desc = p.get("sort_input") == "desc"
        return out == sorted(out, reverse=desc)
    return sorted(out)


def observed(p):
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
