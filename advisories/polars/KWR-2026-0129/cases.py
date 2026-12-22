"""polars grouped min/max after an in-group reverse/sort_by on a sorted-flagged column."""


def cases():
    return [
        ("reverse().max() on sorted-flagged column", True,
         {"g": [1, 1, 1], "x": [1, 2, 3], "op": "rev_max", "sorted": True}),
        ("sort_by(desc).head(2).min() on sorted-flagged column", True,
         {"g": [1, 1, 1], "x": [1, 2, 3], "op": "top2_min", "sorted": True}),
        ("reverse().min() on sorted-flagged column, two groups", True,
         {"g": [1, 1, 2, 2], "x": [1, 5, 2, 9], "op": "rev_min", "sorted": True}),
        ("reverse().max() on unsorted column", False,
         {"g": [1, 1, 1], "x": [3, 1, 2], "op": "rev_max", "sorted": False}),
        ("sort_by(desc).head(2).min() on unsorted column", False,
         {"g": [1, 1, 1], "x": [2, 3, 1], "op": "top2_min", "sorted": False}),
        ("reverse().min() on unsorted column, two groups", False,
         {"g": [1, 1, 2, 2], "x": [5, 1, 9, 2], "op": "rev_min", "sorted": False}),
    ]


def observed(p):
    import polars as pl

    df = pl.DataFrame({"g": p["g"], "x": p["x"]})
    if p["sorted"]:
        # df.sort("x") sets the sorted flag on x, which enables the faulty shortcut.
        df = df.sort("x")
    if p["op"] == "rev_max":
        agg = pl.col("x").reverse().max()
    elif p["op"] == "rev_min":
        agg = pl.col("x").reverse().min()
    else:
        agg = pl.col("x").sort_by("x", descending=True).head(2).min()
    out = df.group_by("g", maintain_order=True).agg(agg)
    return [int(v) for v in out.sort("g")["x"].to_list()]


def expected(p):
    # reverse() and sort_by() only reorder values inside a group; min/max of a group
    # does not depend on the order of its elements, so the answer is the plain
    # group-wise extreme (or the min of the two largest values for top2_min).
    groups = {}
    for g, x in zip(p["g"], p["x"]):
        groups.setdefault(g, []).append(x)
    result = []
    for g in sorted(groups):
        vals = groups[g]
        if p["op"] == "rev_max":
            result.append(max(vals))
        elif p["op"] == "rev_min":
            result.append(min(vals))
        else:  # top2_min: min of the two largest values in the group
            result.append(min(sorted(vals, reverse=True)[:2]))
    return result
