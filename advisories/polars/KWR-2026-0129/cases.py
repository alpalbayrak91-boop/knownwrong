"""polars grouped min/max after an in-group sort_by on a sorted-flagged column."""


def cases():
    return [
        ("sort_by(desc).head(2).min() on sorted-flagged column", True,
         {"g": [1, 1, 1], "x": [1, 2, 3], "op": "top2_min", "sorted": True}),
        ("sort_by(desc).head(2).max() on sorted-flagged column", True,
         {"g": [1, 1, 1], "x": [1, 2, 3], "op": "top2_max", "sorted": True}),
        ("sort_by(desc).head(2).min() on sorted-flagged column, two groups", True,
         {"g": [1, 1, 1, 2, 2, 2], "x": [1, 2, 3, 4, 5, 6], "op": "top2_min", "sorted": True}),
        ("sort_by(desc).head(2).min() on unsorted column", False,
         {"g": [1, 1, 1], "x": [2, 3, 1], "op": "top2_min", "sorted": False}),
        ("sort_by(desc).head(2).max() on unsorted column", False,
         {"g": [1, 1, 1], "x": [3, 1, 2], "op": "top2_max", "sorted": False}),
        ("sort_by(desc).head(2).min() on unsorted column, two groups", False,
         {"g": [1, 1, 1, 2, 2, 2], "x": [3, 1, 2, 6, 4, 5], "op": "top2_min", "sorted": False}),
    ]


def observed(p):
    import polars as pl

    df = pl.DataFrame({"g": p["g"], "x": p["x"]})
    if p["sorted"]:
        # df.sort("x") sets the sorted flag on x, which enables the faulty shortcut.
        df = df.sort("x")
    if p["op"] == "top2_min":
        agg = pl.col("x").sort_by("x", descending=True).head(2).min()
    else:
        agg = pl.col("x").sort_by("x", descending=True).head(2).max()
    out = df.group_by("g", maintain_order=True).agg(agg)
    return [int(v) for v in out.sort("g")["x"].to_list()]


def expected(p):
    # sort_by() only reorders values inside a group; the min/max of the two largest
    # values of a group does not depend on the order of its elements, so the answer
    # is the plain group-wise extreme of the top two values.
    groups = {}
    for g, x in zip(p["g"], p["x"]):
        groups.setdefault(g, []).append(x)
    result = []
    for g in sorted(groups):
        top2 = sorted(groups[g], reverse=True)[:2]
        result.append(min(top2) if p["op"] == "top2_min" else max(top2))
    return result
