"""polars CSE treats two different map_batches callables on the same LazyFrame as one subplan."""


def cases():
    return [
        ("distinct functions, horizontal concat",
         True,
         {"a": [1, 2, 3], "b": [4, 5, 6], "mode": "concat"}),
        ("distinct functions, two rows",
         True,
         {"a": [10, 20], "b": [30, 40], "mode": "concat"}),
        ("distinct functions, single row",
         True,
         {"a": [7], "b": [9], "mode": "concat"}),
        ("same function object, horizontal concat",
         False,
         {"a": [1, 2, 3], "b": [4, 5, 6], "mode": "same_fn"}),
        ("distinct functions, separate collects",
         False,
         {"a": [1, 2, 3], "b": [4, 5, 6], "mode": "separate"}),
        ("distinct functions, single branch only",
         False,
         {"a": [1, 2, 3], "b": [4, 5, 6], "mode": "first_only"}),
    ]


def observed(p):
    import polars as pl

    src = pl.LazyFrame({"a": p["a"], "b": p["b"]})
    if p["mode"] == "same_fn":
        # One callable object used for both branches: legitimate CSE sharing.
        def fn(df):
            return df.select(pl.col("a").alias("x"))

        lf1 = src.map_batches(fn, schema=pl.Schema({"x": pl.Int64}))
        lf2 = src.map_batches(fn, schema=pl.Schema({"x": pl.Int64}))
        r1 = lf1.collect()
        r2 = lf2.collect()
        return {"x1": r1["x"].to_list(), "x2": r2["x"].to_list()}

    lf1 = src.map_batches(
        lambda df: df.select(pl.col("a").alias("x")),
        schema=pl.Schema({"x": pl.Int64}),
    )
    lf2 = src.map_batches(
        lambda df: df.select(pl.col("b").alias("y")),
        schema=pl.Schema({"y": pl.Int64}),
    )

    if p["mode"] == "separate":
        r1 = lf1.collect()
        r2 = lf2.collect()
        return {"x": r1["x"].to_list(), "y": r2["y"].to_list()}

    if p["mode"] == "first_only":
        r1 = lf1.collect()
        return {"x": r1["x"].to_list()}

    # mode == "concat": two distinct callables on the same source, combined horizontally.
    lf = pl.concat([lf1, lf2], how="horizontal")
    result = lf.collect()
    return {"columns": list(result.columns),
            "data": {c: result[c].to_list() for c in result.columns}}


def expected(p):
    # Each map_batches must run its own function independently (issue #26808):
    # branch 1 selects column "a" renamed to "x", branch 2 selects "b" renamed to "y".
    x = list(p["a"])
    y = list(p["b"])
    if p["mode"] == "same_fn":
        # Same callable on both branches: both produce column "x" from "a".
        return {"x1": x, "x2": x}
    if p["mode"] == "separate":
        return {"x": x, "y": y}
    if p["mode"] == "first_only":
        return {"x": x}
    # Horizontal concat places the two single-column frames side by side.
    return {"columns": ["x", "y"], "data": {"x": x, "y": y}}
