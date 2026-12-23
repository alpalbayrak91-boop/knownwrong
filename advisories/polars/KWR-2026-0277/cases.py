"""polars list.eval() can read sliced-out values from a later, one-row sliced chunk."""


def cases():
    return [
        ("first, one-row later chunk sliced at row 1", True,
         {"rows": [[0], [1]], "slice_offset": 1, "slice_length": 1, "expr": "first"}),
        ("first, same layout with different values", True,
         {"rows": [[10], [20]], "slice_offset": 1, "slice_length": 1, "expr": "first"}),
        ("sum, one-row later chunk sliced at row 1", True,
         {"rows": [[0, 5], [1, 6]], "slice_offset": 1, "slice_length": 1, "expr": "sum"}),
        ("first, later chunk contains two sliced rows", False,
         {"rows": [[0], [1], [2]], "slice_offset": 1, "slice_length": 2, "expr": "first"}),
        ("first, one-row later chunk starts at offset zero", False,
         {"rows": [[0], [1]], "slice_offset": 0, "slice_length": 1, "expr": "first"}),
        ("sum, later chunk is not sliced", False,
         {"rows": [[0, 5], [1, 6]], "slice_offset": 0, "slice_length": 2, "expr": "sum"}),
    ]


def observed(p):
    import polars as pl
    df = pl.DataFrame({"list": p["rows"]})
    # Keep the sliced frame as a separate chunk rather than copying its values.
    df = pl.concat(
        [df, df.slice(p["slice_offset"], p["slice_length"])],
        rechunk=False,
    )
    if p["expr"] == "first":
        expr = pl.element().first()
    else:
        expr = pl.element().sum()
    return df.select(pl.col("list").list.eval(expr))["list"].to_list()


def expected(p):
    # list.eval is documented to "run any polars expression on the sub-lists'
    # values". Slicing and concatenation determine the rows, but cannot replace
    # a row's values with other values from its source buffer.
    start = p["slice_offset"]
    stop = start + p["slice_length"]
    rows = [list(row) for row in p["rows"]]
    rows += [list(row) for row in p["rows"][start:stop]]
    if p["expr"] == "first":
        return [[row[0]] for row in rows]
    return [[sum(row)] for row in rows]
