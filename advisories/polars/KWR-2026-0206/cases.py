"""A stale ascending flag makes polars reverse, rather than sort, grouped maxima."""


def cases():
    return [
        (
            "issue reproduction: descending maxima become ascending",
            True,
            {
                "s": ["a", "b", "b", "b"],
                "z": [1, 2, 0, None],
                "pre_sort": "ascending",
            },
        ),
        (
            "same pattern with larger integers",
            True,
            {
                "s": ["x", "y", "y", "y"],
                "z": [10, 30, 5, None],
                "pre_sort": "ascending",
            },
        ),
        (
            "same pattern with negative integers",
            True,
            {
                "s": ["u", "v", "v", "v"],
                "z": [-1, 5, -10, None],
                "pre_sort": "ascending",
            },
        ),
        (
            "near miss: group maxima really are ascending",
            False,
            {
                "s": ["a", "b", "b", "b"],
                "z": [2, 1, 0, None],
                "pre_sort": "ascending",
            },
        ),
        (
            "near miss: no ascending pre-sort",
            False,
            {
                "s": ["b", "a", "b", "b"],
                "z": [2, 1, 0, None],
                "pre_sort": None,
            },
        ),
        (
            "near miss: pre-sort is descending",
            False,
            {
                "s": ["a", "b", "b", "b"],
                "z": [1, 2, 0, None],
                "pre_sort": "descending",
            },
        ),
    ]


def observed(p):
    import polars as pl

    df = pl.DataFrame({"s": p["s"], "z": p["z"]})
    if p["pre_sort"] is not None:
        df = df.sort(
            "z",
            descending=p["pre_sort"] == "descending",
            nulls_last=True,
        )
    grouped = df.group_by("s", maintain_order=True).agg(
        pl.col("z").max().alias("max_z")
    )
    out = grouped.sort("max_z", descending=True, nulls_last=True)
    return out["max_z"].to_list()


def expected(p):
    # DataFrame.sort documents descending=True as "Sort in descending order".
    # max() ignores nulls; every group here has a non-null maximum, and the
    # maxima are distinct, so their sorted values identify the unique row order.
    maxima = {}
    for key, value in zip(p["s"], p["z"]):
        if value is None:
            continue
        if key not in maxima or value > maxima[key]:
            maxima[key] = value
    return sorted(maxima.values(), reverse=True)
