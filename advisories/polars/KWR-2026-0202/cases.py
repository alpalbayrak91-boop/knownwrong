"""polars: slicing a multi-row-group parquet scan to a later row-group boundary
restarts with_row_index at 0."""


def cases():
    return [
        ("two row groups, slice starts at the second row group", True,
         {"n_rows": 20, "row_group_size": 10, "offset": 10, "length": 5,
          "index_before_slice": True}),
        ("three row groups, slice starts at the third row group", True,
         {"n_rows": 30, "row_group_size": 10, "offset": 20, "length": 4,
          "index_before_slice": True}),
        ("four row groups, slice starts at the fourth row group", True,
         {"n_rows": 40, "row_group_size": 10, "offset": 30, "length": 6,
          "index_before_slice": True}),
        ("offset inside the first row group, not a boundary", False,
         {"n_rows": 20, "row_group_size": 10, "offset": 5, "length": 5,
          "index_before_slice": True}),
        ("index added only after slicing a later row group", False,
         {"n_rows": 20, "row_group_size": 10, "offset": 10, "length": 5,
          "index_before_slice": False}),
        ("single row group, slice starts at zero", False,
         {"n_rows": 20, "row_group_size": 20, "offset": 0, "length": 5,
          "index_before_slice": True}),
    ]


def observed(p):
    import os
    import tempfile

    import polars as pl

    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, "data.parquet")
        pl.DataFrame({"ref": list(range(p["n_rows"]))}).write_parquet(
            path, row_group_size=p["row_group_size"]
        )
        lf = pl.scan_parquet(path)
        if p["index_before_slice"]:
            lf = lf.with_row_index().slice(p["offset"], p["length"])
        else:
            lf = lf.slice(p["offset"], p["length"]).with_row_index()
        df = lf.collect()
        return {"index": df["index"].to_list(), "ref": df["ref"].to_list()}


def expected(p):
    # with_row_index() is documented to add a row index "starting at 0" to the
    # frame on which it is called. slice(offset, length) selects existing rows
    # rather than renumbering them. Thus an index added before slicing retains
    # the original positions, while one added afterwards starts at zero on the
    # selected rows.
    positions = list(range(p["offset"], p["offset"] + p["length"]))
    if p["index_before_slice"]:
        index = positions
    else:
        index = list(range(p["length"]))
    return {"index": index, "ref": positions}
