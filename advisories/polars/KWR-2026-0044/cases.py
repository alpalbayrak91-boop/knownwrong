"""polars counts null elements when count() directly wraps cum_sum() inside over()."""


def cases():
    return [
        ("nested cum_sum count, one null", True,
         {"g": [1, 1, 1], "x": [1, 2, None], "mode": "nested"}),
        ("nested cum_sum count, two nulls", True,
         {"g": [1, 1, 1, 1], "x": [1, 2, None, None], "mode": "nested"}),
        ("nested cum_sum count, nulls in two groups", True,
         {"g": [1, 1, 1, 2, 2, 2, 2],
          "x": [1, 2, None, 4, 5, 6, None], "mode": "nested"}),
        ("nested cum_sum count, no nulls", False,
         {"g": [1, 1, 1], "x": [1, 2, 3], "mode": "nested"}),
        ("plain count with a null", False,
         {"g": [1, 1, 1], "x": [1, 2, None], "mode": "plain"}),
        ("materialized cum_sum count with a null", False,
         {"g": [1, 1, 1], "x": [1, 2, None], "mode": "materialized"}),
    ]


def observed(p):
    import polars as pl

    df = pl.DataFrame({"g": p["g"], "x": p["x"]})
    if p["mode"] == "nested":
        out = df.with_columns(
            pl.col("x").cum_sum().count().over("g").alias("c")
        )
    elif p["mode"] == "plain":
        out = df.with_columns(pl.col("x").count().over("g").alias("c"))
    else:
        out = df.with_columns(
            pl.col("x").cum_sum().over("g").alias("cumulative")
        ).with_columns(
            pl.col("cumulative").count().over("g").alias("c")
        )
    return [int(v) for v in out["c"].to_list()]


def expected(p):
    # Polars documents count() as "Count the number of non-null values in this
    # column." Reproduce each group's cumulative sum: null inputs remain null and
    # do not advance the total. Count its non-null values, then broadcast that
    # count to the group's rows. The plain near miss counts the original x values.
    groups = {}
    totals = {}
    for g, x in zip(p["g"], p["x"]):
        if p["mode"] == "plain":
            value = x
        elif x is None:
            value = None
        else:
            totals[g] = totals.get(g, 0) + x
            value = totals[g]
        groups.setdefault(g, []).append(value)

    counts = {
        g: sum(1 for value in values if value is not None)
        for g, values in groups.items()
    }
    return [counts[g] for g in p["g"]]
