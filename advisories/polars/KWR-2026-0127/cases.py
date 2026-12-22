"""polars.Series.slice with a negative offset beyond the start drops trailing rows."""


def cases():
    return [
        ("offset -5 on length 3", True, {"values": [1, 2, 3], "offset": -5}),
        ("offset -4 on length 3", True, {"values": [1, 2, 3], "offset": -4}),
        ("offset -10 on length 4", True, {"values": [10, 20, 30, 40], "offset": -10}),
        ("offset -3 on length 3 (exactly the start)", False, {"values": [1, 2, 3], "offset": -3}),
        ("offset -2 on length 3", False, {"values": [1, 2, 3], "offset": -2}),
        ("offset 1 on length 3", False, {"values": [1, 2, 3], "offset": 1}),
    ]


def observed(p):
    import polars as pl
    return pl.Series("a", p["values"]).slice(p["offset"]).to_list()


def expected(p):
    # Polars documents slice(offset, length) as: "a negative offset starts that many
    # elements from the end of the series". Starting before the beginning of the
    # series therefore yields the whole series (as DataFrame.slice and Expr.slice do).
    values, offset = p["values"], p["offset"]
    n = len(values)
    start = offset if offset >= 0 else max(n + offset, 0)
    return values[start:]
