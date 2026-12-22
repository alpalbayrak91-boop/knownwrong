"""polars group_by quantile with a per-group quantile expression reuses one frame-wide q for all groups."""


def cases():
    # Each case is a cross join of x with q: every group (one per q value) holds all of x.
    # Trigger: the per-group q values differ AND at least one group's own q selects a
    # different order statistic than the frame-wide first q, so reusing it is observable.
    return [
        ("q 0.0/0.5/1.0", True, {"x": [1, 2, 3], "q": [0.0, 0.5, 1.0]}),
        ("q 0.25/0.75", True, {"x": [10, 20, 30, 40], "q": [0.25, 0.75]}),
        ("q 0.1/0.9", True, {"x": [1, 2, 3, 4, 5], "q": [0.1, 0.9]}),
        ("all groups same q 0.5", False, {"x": [1, 2, 3], "q": [0.5, 0.5, 0.5]}),
        ("single group q 0.5", False, {"x": [1, 2, 3], "q": [0.5]}),
        ("constant x, differing q", False, {"x": [7, 7, 7], "q": [0.0, 0.5, 1.0]}),
    ]


def observed(p):
    import polars as pl

    x = pl.DataFrame({"x": p["x"]})
    q = pl.DataFrame({"q": p["q"]})
    out = (
        x.join(q, how="cross")
        .group_by("q")
        .agg(pl.col("x").quantile(pl.col("q").first()).alias("v"))
        .sort("q")
    )
    return [float(v) for v in out["v"].to_list()]


def expected(p):
    # Polars' default quantile interpolation is "nearest": the value at index
    # round(q * (n - 1)) of the sorted group values. Each group holds all of x,
    # and its quantile is the group's own q value.
    xs = sorted(p["x"])
    n = len(xs)
    result = []
    for q in sorted(set(p["q"])):
        idx = int(round(q * (n - 1)))
        result.append(float(xs[idx]))
    return result
