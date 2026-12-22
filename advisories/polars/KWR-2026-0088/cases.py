"""polars: filter(fill_null(True)) after a lazy left join retains False-flag rows (issue #10058)."""


def cases():
    return [
        ("left join, fill_null(True), one False flag, one unmatched",
         True,
         {"ids": [0, 1, 2], "keys": [0, 1], "flags": [True, False], "fill": True}),
        ("left join, fill_null(True), two False flags, one unmatched",
         True,
         {"ids": [0, 1, 2, 3], "keys": [0, 1, 2], "flags": [True, False, False], "fill": True}),
        ("left join, fill_null(True), all matched flags False, one unmatched",
         True,
         {"ids": [0, 1, 2], "keys": [0, 1], "flags": [False, False], "fill": True}),
        ("left join, fill_null(True), no False flags (all matched True)",
         False,
         {"ids": [0, 1, 2], "keys": [0, 1], "flags": [True, True], "fill": True}),
        ("left join, fill_null(False), one False flag, one unmatched",
         False,
         {"ids": [0, 1, 2], "keys": [0, 1], "flags": [True, False], "fill": False}),
        ("inner join, fill_null(True), one False flag",
         False,
         {"ids": [0, 1, 2], "keys": [0, 1], "flags": [True, False], "fill": True, "how": "inner"}),
    ]


def observed(p):
    import polars as pl

    ids = pl.LazyFrame({"id": p["ids"]})
    filters = pl.LazyFrame({"id": p["keys"], "flag": p["flags"]})
    how = p.get("how", "left")
    joined = ids.join(filters, how=how, on="id")
    pred = pl.col("flag").fill_null(p["fill"])
    return joined.filter(pred).collect()["id"].to_list()


def expected(p):
    # A left join keeps every row of the left frame; the right columns are null when the
    # key has no match. The filter keeps a row when the flag is True, or when the flag is
    # null and the fill value is True. An inner join keeps only matched rows.
    how = p.get("how", "left")
    right = dict(zip(p["keys"], p["flags"]))
    out = []
    for i in p["ids"]:
        if i in right:
            flag = right[i]
        elif how == "inner":
            continue
        else:
            flag = None
        keep = bool(p["fill"]) if flag is None else bool(flag)
        if keep:
            out.append(i)
    return out
