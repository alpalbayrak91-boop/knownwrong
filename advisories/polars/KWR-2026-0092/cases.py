"""polars: slice-then-sort on a Categorical column re-encodes the physical codes."""


def cases():
    return [
        ("slice(1) then sort, 2 categories", True,
         {"values": ["a", "b"], "slice_offset": 1, "sort": True}),
        ("slice(2) then sort, 3 categories", True,
         {"values": ["a", "b", "c"], "slice_offset": 2, "sort": True}),
        ("slice(1) then sort, 3 categories, keep last", True,
         {"values": ["a", "b", "c"], "slice_offset": 2, "sort": True}),
        ("no slice, sort", False,
         {"values": ["a", "b"], "slice_offset": 0, "sort": True}),
        ("slice(1), no sort", False,
         {"values": ["a", "b"], "slice_offset": 1, "sort": False}),
        ("slice(1) then sort, two remaining categories", False,
         {"values": ["a", "b", "c"], "slice_offset": 1, "sort": True}),
        ("slice(0) then sort, surviving code is zero", False,
         {"values": ["a", "b"], "slice_offset": 0, "sort": True}),
    ]


def observed(p):
    import polars as pl
    values = p["values"]
    # Build the Categorical column by casting a plain string column, which works on
    # every release (the Series(dtype=...) keyword did not exist in early versions).
    df = pl.DataFrame({"x": values, "y": [1] * len(values)}).with_columns(
        pl.col("x").cast(pl.Categorical)
    )
    df = df.slice(p["slice_offset"])
    if p["sort"]:
        df = df.sort("x")
    return df.select(pl.col("x").to_physical()).to_series().to_list()


def expected(p):
    # A Categorical column is created from the given strings in order of first appearance,
    # so the physical code of values[i] is i. Slicing and sorting must not change the
    # encoding of the categories that remain: the code of a string is a property of the
    # column's category mapping, not of the row position.
    values = p["values"]
    codes = {v: i for i, v in enumerate(values)}
    remaining = values[p["slice_offset"]:]
    if p["sort"]:
        remaining = sorted(remaining)
    return [codes[v] for v in remaining]
