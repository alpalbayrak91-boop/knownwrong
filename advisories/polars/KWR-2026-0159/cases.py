"""Slice pushdown can hide an is_in length mismatch and return booleans from sliced operands."""


def cases():
    return [
        ("lengths 5 and 2, slice(-2, 1)", True,
         {"values": [0, 1, 2, 3, 4], "other": [[3], [1]], "offset": -2, "length": 1}),
        ("lengths 5 and 2, slice(-1, 1)", True,
         {"values": [0, 1, 2, 3, 4], "other": [[3], [1]], "offset": -1, "length": 1}),
        ("lengths 5 and 2, slice(-3, 2)", True,
         {"values": [0, 1, 2, 3, 4], "other": [[3], [1]], "offset": -3, "length": 2}),
        ("lengths 5 and 2, slice(0, 2)", True,
         {"values": [0, 1, 2, 3, 4], "other": [[3], [1]], "offset": 0, "length": 2}),
        ("equal lengths, slice(-1, 2)", False,
         {"values": [0, 1, 2, 3, 4], "other": [[0], [1], [2], [3], [4]],
          "offset": -1, "length": 2}),
        ("equal lengths, nonmember in last row", False,
         {"values": [0, 1, 2, 3, 4], "other": [[0], [9], [2], [8], [7]],
          "offset": -1, "length": 1}),
        ("equal lengths, nonnegative offset", False,
         {"values": [0, 1, 2, 3, 4], "other": [[0], [9], [2], [8], [4]],
          "offset": 0, "length": 2}),
    ]


def observed(p):
    import polars as pl
    q = pl.LazyFrame().select(
        pl.lit(pl.Series(p["values"]))
        .is_in(pl.Series(p["other"]))
        .slice(p["offset"], p["length"])
    )
    return q.collect().to_series().to_list()


def expected(p):
    values, other = p["values"], p["other"]
    if len(values) != len(other):
        # The slice is applied after is_in and cannot repair its length mismatch.
        # The issue's documented expected behavior is: "2nd query should raise
        # the same error as the 1st."
        return "ShapeError"

    # With a list-typed right-hand Series, is_in checks each value against the
    # list on the corresponding row. Only then are the resulting booleans sliced.
    flags = [value in choices for value, choices in zip(values, other)]
    n = len(flags)
    start = p["offset"] if p["offset"] >= 0 else max(n + p["offset"], 0)
    return flags[start:start + p["length"]]
