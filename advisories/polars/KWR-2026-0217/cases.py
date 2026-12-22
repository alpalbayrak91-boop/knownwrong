"""polars: first/last after an empty slice can return a one-row group's original value."""


def cases():
    return [
        ("first, empty slice of one-row group", True,
         {"values": [456], "offset": 1, "length": 2, "op": "first"}),
        ("last, empty slice of one-row group", True,
         {"values": [456], "offset": 1, "length": 2, "op": "last"}),
        ("first, empty slice of another one-row group", True,
         {"values": [-7], "offset": 1, "length": 2, "op": "first"}),
        ("first, non-empty slice of one-row group", False,
         {"values": [456], "offset": 0, "length": 2, "op": "first"}),
        ("last, non-empty slice of one-row group", False,
         {"values": [456], "offset": 0, "length": 2, "op": "last"}),
        ("first, empty slice of three-row group", False,
         {"values": [10, 20, 30], "offset": 3, "length": 2, "op": "first"}),
        ("last, interior slice of three-row group", False,
         {"values": [10, 20, 30], "offset": 1, "length": 2, "op": "last"}),
    ]


def observed(p):
    import polars as pl

    df = pl.DataFrame({
        "key": [1] * len(p["values"]),
        "value": p["values"],
    })
    sliced = pl.col("value").slice(p["offset"], p["length"])
    expr = getattr(sliced, p["op"])()
    result = df.group_by("key").agg(expr).sort("key")["value"].to_list()
    return result[0]


def expected(p):
    # Issue #20115 states: "A slice produces a subsequence and first/last
    # operators should act on the subsequence directly." Python slicing gives
    # that subsequence; first/last of an empty subsequence is null (None).
    sub = p["values"][p["offset"]:p["offset"] + p["length"]]
    if not sub:
        return None
    return sub[0] if p["op"] == "first" else sub[-1]
