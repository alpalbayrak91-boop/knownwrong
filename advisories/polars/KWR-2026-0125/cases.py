"""Non-prefix string slicing can leave a stale sorted flag in polars."""


def cases():
    return [
        ("slice(1) then min", True, {"values": ["xb", "ya", "zc"], "op": "slice", "offset": 1, "length": None, "agg": "min"}),
        ("slice(1) then sort", True, {"values": ["xb", "ya", "zc"], "op": "slice", "offset": 1, "length": None, "agg": "sort"}),
        ("slice(1) then max", True, {"values": ["za", "yb", "xc"], "op": "slice", "offset": 1, "length": None, "agg": "max"}),
        ("tail(2) then max", True, {"values": ["ab", "abc", "b", "ba"], "op": "tail", "offset": None, "length": 2, "agg": "max"}),
        ("tail(2) then sort", True, {"values": ["ab", "abc", "b", "ba"], "op": "tail", "offset": None, "length": 2, "agg": "sort"}),
        ("slice(0, 1) prefix keeps order", False, {"values": ["xb", "ya", "zc"], "op": "slice", "offset": 0, "length": 1, "agg": "min"}),
        ("slice(0, 2) prefix keeps order", False, {"values": ["xb", "ya", "zc"], "op": "slice", "offset": 0, "length": 2, "agg": "max"}),
        ("head(1) prefix keeps order", False, {"values": ["ab", "abc", "b", "ba"], "op": "head", "offset": None, "length": 1, "agg": "max"}),
        ("slice(1) on unsorted input", False, {"values": ["zc", "xb", "ya"], "op": "slice", "offset": 1, "length": None, "agg": "min", "sort_input": False}),
    ]


def _transform(values, p):
    # The substring values themselves are correct; only the sorted metadata is stale.
    if p["op"] == "slice":
        off = p["offset"]
        if p["length"] is None:
            return [v[off:] for v in values]
        return [v[off:off + p["length"]] for v in values]
    if p["op"] == "tail":
        n = p["length"]
        return [v[-n:] for v in values]
    return [v[:p["length"]] for v in values]


def expected(p):
    # For these ASCII strings, Python's lexicographic ordering is the ordering of
    # the actual values: min/max select an extremum and sort orders all values.
    # A sortedness flag is only an optimization hint and cannot change those values.
    out = _transform(p["values"], p)
    if p["agg"] == "min":
        return min(out)
    if p["agg"] == "max":
        return max(out)
    return sorted(out)


def observed(p):
    import polars as pl

    s = pl.Series("a", p["values"])
    # The explicit near miss leaves the input unsorted; all other cases sort it.
    if p.get("sort_input", True):
        s = s.sort()
    if p["op"] == "slice":
        if p["length"] is None:
            s = s.str.slice(p["offset"])
        else:
            s = s.str.slice(p["offset"], p["length"])
    elif p["op"] == "tail":
        s = s.str.tail(p["length"])
    else:
        s = s.str.head(p["length"])

    if p["agg"] == "min":
        return s.min()
    if p["agg"] == "max":
        return s.max()
    return s.sort().to_list()
