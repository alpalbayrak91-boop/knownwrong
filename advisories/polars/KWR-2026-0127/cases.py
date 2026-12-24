"""polars.Series.slice with a negative offset beyond the start drops trailing rows."""


def cases():
    return [
        ("offset -5 on length 3", True, {"values": [1, 2, 3], "offset": -5, "length": None}),
        ("offset -4 on length 3", True, {"values": [1, 2, 3], "offset": -4, "length": None}),
        ("offset -2 on length 1", True, {"values": [42], "offset": -2, "length": None}),
        ("offset -10 on length 4 with null", True, {"values": [10, None, 30, 40], "offset": -10, "length": None}),
        ("offset -3 on length 3 (exact start)", False, {"values": [1, 2, 3], "offset": -3, "length": None}),
        ("offset -5 with explicit length 3", False, {"values": [1, 2, 3], "offset": -5, "length": 3}),
        ("offset -2 on empty series", False, {"values": [], "offset": -2, "length": None}),
        ("offset 1 on length 3", False, {"values": [1, 2, 3], "offset": 1, "length": None}),
    ]


def observed(p):
    import polars as pl
    s = pl.Series("a", p["values"], dtype=pl.Int64)
    if p.get("length") is None:
        return s.slice(p["offset"]).to_list()
    return s.slice(p["offset"], p["length"]).to_list()


def expected(p):
    values = p["values"]
    offset = p["offset"]
    length = p.get("length")
    n = len(values)
    if length is None:
        start = offset if offset >= 0 else max(n + offset, 0)
        return values[start:]
    if offset >= 0:
        return values[offset:offset + length]
    raw_start = n + offset
    if raw_start < 0:
        keep = max(length + raw_start, 0)
        return values[:keep]
    return values[raw_start:raw_start + length]
