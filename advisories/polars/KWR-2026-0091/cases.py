"""polars DataFrame.vstack on a zero-column, zero-row frame drops the appended height."""


def cases():
    return [
        ("empty frame + 3-row frame", True, {"empty": True, "values": [1, 2, 3]}),
        ("empty frame + 1-row frame", True, {"empty": True, "values": [7]}),
        ("empty frame + 4-row frame", True, {"empty": True, "values": [1, 2, 3, 4]}),
        ("non-empty frame + 3-row frame", False, {"empty": False, "values": [1, 2, 3]}),
        ("non-empty frame + 1-row frame", False, {"empty": False, "values": [7]}),
        ("non-empty frame + 4-row frame", False, {"empty": False, "values": [1, 2, 3, 4]}),
    ]


def observed(p):
    import polars as pl
    if p["empty"]:
        base = pl.DataFrame()
    else:
        base = pl.DataFrame({"data": [0]})
    other = pl.DataFrame({"data": p["values"]})
    out = base.vstack(other)
    return [out.height, out.width]


def expected(p):
    # vstack appends the rows of `other` below the rows of the receiver, so the
    # resulting height is the sum of the two heights and the width is the number
    # of columns (both frames have the single column "data").
    base_height = 0 if p["empty"] else 1
    return [base_height + len(p["values"]), 1]
