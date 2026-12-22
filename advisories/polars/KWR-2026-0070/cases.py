"""polars: replace_strict(...).over() returns the default instead of the mapped value."""


def cases():
    return [
        ("over cat, default -1", True,
         {"cat": ["a", "b", "a", "a", "b"], "keys": ["a", "b", "c"], "vals": [102, 100, 101], "default": -1}),
        ("over cat, default 0", True,
         {"cat": ["x", "y", "y", "x"], "keys": ["x", "y"], "vals": [1, 2], "default": 0}),
        ("over data, default -9", True,
         {"cat": ["a", "b", "a", "b"], "keys": ["a", "b"], "vals": [10, 20], "default": -9}),
        ("over cat, single group", False,
         {"cat": ["a", "a", "a"], "keys": ["a", "b"], "vals": [5, 6], "default": -1}),
        ("over cat, default 0, single key", False,
         {"cat": ["a", "a", "a"], "keys": ["a"], "vals": [3], "default": 0}),
        ("over cat, all values equal first key", False,
         {"cat": ["a", "a", "a", "a"], "keys": ["a", "b"], "vals": [7, 8], "default": -1}),
    ]


def observed(p):
    import polars as pl

    df = pl.DataFrame({"cat": p["cat"], "data": list(range(len(p["cat"])))})
    keys = pl.Series("k", p["keys"])
    vals = pl.Series("v", p["vals"])
    expr = pl.col("cat").replace_strict(keys, vals, default=p["default"]).over("cat")
    return df.select(expr.alias("out"))["out"].to_list()


def expected(p):
    # replace_strict is an elementwise mapping: each value of the column is replaced by the
    # value paired with it in the lookup, or by `default` when it is absent from the lookup.
    # over() only defines the grouping context and must not change an elementwise result.
    mapping = dict(zip(p["keys"], p["vals"]))
    return [mapping.get(c, p["default"]) for c in p["cat"]]
