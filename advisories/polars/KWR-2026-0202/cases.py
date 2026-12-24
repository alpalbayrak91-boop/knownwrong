"""polars: slicing a row-indexed parquet scan under row-group parallelism shifts row indices down
by the number of skipped rows in earlier row groups (issue #20485, PR #20508)."""


def cases():
    return [
        ("two row groups, 1 data col, slice starts at second row group", True,
         {"n_rows": 20, "row_group_size": 10, "offset": 10, "length": 5,
          "index_before_slice": True, "n_cols": 1, "parallel": "auto"}),
        ("three row groups, 2 data cols, slice starts inside second row group", True,
         {"n_rows": 30, "row_group_size": 10, "offset": 15, "length": 3,
          "index_before_slice": True, "n_cols": 2, "parallel": "auto"}),
        ("three row groups, 2 data cols, slice spans from RG0 into RG1", True,
         {"n_rows": 30, "row_group_size": 10, "offset": 8, "length": 5,
          "index_before_slice": True, "n_cols": 2, "parallel": "auto"}),
        ("two row groups, 2 data cols, parallel=row_groups", True,
         {"n_rows": 20, "row_group_size": 10, "offset": 10, "length": 5,
          "index_before_slice": True, "n_cols": 2, "parallel": "row_groups"}),
        ("two row groups, 2 data cols, parallel=auto chooses columns", False,
         {"n_rows": 20, "row_group_size": 10, "offset": 10, "length": 5,
          "index_before_slice": True, "n_cols": 2, "parallel": "auto"}),
        ("offset inside the first row group, not reaching RG1", False,
         {"n_rows": 20, "row_group_size": 10, "offset": 5, "length": 5,
          "index_before_slice": True, "n_cols": 1, "parallel": "auto"}),
        ("index added only after slicing a later row group", False,
         {"n_rows": 20, "row_group_size": 10, "offset": 10, "length": 5,
          "index_before_slice": False, "n_cols": 1, "parallel": "auto"}),
        ("single row group, slice starts at zero", False,
         {"n_rows": 20, "row_group_size": 20, "offset": 0, "length": 5,
          "index_before_slice": True, "n_cols": 1, "parallel": "auto"}),
    ]


def observed(p):
    import os
    import tempfile

    import polars as pl

    n_cols = p.get("n_cols", 1)
    parallel = p.get("parallel", "auto")
    via_scan = p.get("via_scan", False)
    streaming = p.get("streaming", False)

    data = {"ref": list(range(p["n_rows"]))}
    if n_cols >= 2:
        data["extra"] = [i % 3 for i in range(p["n_rows"])]

    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, "data.parquet")
        pl.DataFrame(data).write_parquet(path, row_group_size=p["row_group_size"])
        if via_scan and p["index_before_slice"]:
            lf = pl.scan_parquet(path, parallel=parallel, row_index_name="index")
            lf = lf.slice(p["offset"], p["length"])
        else:
            lf = pl.scan_parquet(path, parallel=parallel)
            if p["index_before_slice"]:
                lf = lf.with_row_index().slice(p["offset"], p["length"])
            else:
                lf = lf.slice(p["offset"], p["length"]).with_row_index()
        df = lf.collect(streaming=streaming)
        return {"index": df["index"].to_list(), "ref": df["ref"].to_list()}


def expected(p):
    # with_row_index() assigns 0-based positions before slice(); slice() retains them.
    end = min(p["n_rows"], p["offset"] + p["length"])
    start = min(p["n_rows"], p["offset"])
    positions = list(range(start, end))
    if p["index_before_slice"]:
        index = positions
    else:
        index = list(range(len(positions)))
    return {"index": index, "ref": positions}
