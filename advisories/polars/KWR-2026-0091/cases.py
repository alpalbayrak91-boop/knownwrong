"""polars DataFrame.vstack and vertical concat on a zero-column frame keep height 0."""


def cases():
    return [
        ("empty frame vstack 3-row frame", True,
         {"op": "vstack", "in_place": False, "base_cols": 0, "base_rows": 0, "other_rows": 3, "other_cols": 1}),
        ("empty frame vstack in_place=True", True,
         {"op": "vstack", "in_place": True, "base_cols": 0, "base_rows": 0, "other_rows": 2, "other_cols": 2}),
        ("vertical concat starting with empty frame", True,
         {"op": "concat_vertical", "in_place": False, "base_cols": 0, "base_rows": 0, "other_rows": 4, "other_cols": 1}),
        ("0-row 1-col frame vstack 3-row frame", False,
         {"op": "vstack", "in_place": False, "base_cols": 1, "base_rows": 0, "other_rows": 3, "other_cols": 1}),
        ("non-empty frame vstack 3-row frame", False,
         {"op": "vstack", "in_place": False, "base_cols": 1, "base_rows": 2, "other_rows": 3, "other_cols": 1}),
        ("empty frame vstack 0-row 1-col frame", False,
         {"op": "vstack", "in_place": False, "base_cols": 0, "base_rows": 0, "other_rows": 0, "other_cols": 1}),
        ("diagonal concat starting with empty frame", False,
         {"op": "concat_diagonal", "in_place": False, "base_cols": 0, "base_rows": 0, "other_rows": 3, "other_cols": 2}),
    ]


def _make_frames(p):
    import polars as pl

    col_names = [f"c{i}" for i in range(p["other_cols"])]
    if p["base_cols"] == 0:
        base = pl.DataFrame()
    else:
        base = pl.DataFrame(
            {c: pl.Series(list(range(p["base_rows"])), dtype=pl.Int64) for c in col_names}
        )
    other = pl.DataFrame(
        {c: pl.Series(list(range(p["other_rows"])), dtype=pl.Int64) for c in col_names}
    )
    return base, other


def observed(p):
    import polars as pl

    base, other = _make_frames(p)
    if p["op"] == "vstack":
        out = base.vstack(other, in_place=p["in_place"])
    elif p["op"] == "concat_vertical":
        out = pl.concat([base, other], how="vertical")
    else:
        out = pl.concat([base, other], how="diagonal")
    return [out.height, out.width]


def expected(p):
    # Stacking appends the rows of other below base; width is the number of columns.
    return [p["base_rows"] + p["other_rows"], p["other_cols"]]
