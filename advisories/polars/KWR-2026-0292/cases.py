"""polars: head(n) after group_by().map_groups() is ignored by slice pushdown."""


def cases():
    return [
        ("head(1) after map_groups, 5 output rows", True, {"n": 1}),
        ("head(3) after map_groups, 5 output rows", True, {"n": 3}),
        ("head(4) after map_groups, 5 output rows", True, {"n": 4}),
        ("head(5), exactly the output row count", False, {"n": 5}),
        ("head(6), one more than the output row count", False, {"n": 6}),
        ("head(10), more than the output row count", False, {"n": 10}),
    ]


def observed(p):
    import polars as pl

    schema = {"a": pl.Float64, "b": pl.Float64}
    lf = pl.LazyFrame(
        data={
            "a": [1.0, 2.0, 3.0, 4.0, 5.0],
            "b": [90.0, 80.0, 70.0, 60.0, 50.0],
        },
        schema=schema,
    )
    query = (
        lf.group_by("a", maintain_order=True)
        .map_groups(lambda df: df * 2.0, schema=schema)
        .head(p["n"])
    )
    out = query.collect()
    return [float(value) for value in out.get_column("a").to_list()]


def expected(p):
    # Each one-row group is doubled, and maintain_order=True preserves key order.
    keys = [2.0 * key for key in range(1, 6)]
    # Polars documents head(n) as "Get the first n rows"; if fewer than n rows
    # exist, all of them are returned. List slicing implements both rules.
    return keys[: p["n"]]
