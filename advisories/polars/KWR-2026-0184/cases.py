"""polars list.agg(pl.element().explode()) shifts values between nested-list rows."""


def cases():
    return [
        ("empty first row, then two values", True,
         {"rows": [[[]], [[1, 2]]]}),
        ("two values, then an empty last row", True,
         {"rows": [[[1, 2]], [[]]]}),
        ("empty first row, negative and positive values", True,
         {"rows": [[[]], [[-7, 9]]]}),
        ("single non-empty row", False,
         {"rows": [[[1, 2]]]}),
        ("two non-empty rows", False,
         {"rows": [[[1, 2]], [[3, 4]]]}),
        ("empty row followed by only one value", False,
         {"rows": [[[]], [[5]]]}),
    ]


def observed(p):
    import polars as pl
    s = pl.Series(p["rows"], dtype=pl.List(pl.List(pl.Int64)))
    return s.list.agg(pl.element().explode()).to_list()


def expected(p):
    # list.agg applies the expression independently to each outer row. Exploding
    # [[]] yields [], while exploding [[1, 2]] yields [1, 2]; thus each output
    # row is the concatenation of that input row's inner lists, in order.
    return [[value for inner in row for value in inner] for row in p["rows"]]
