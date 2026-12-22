"""polars DataFrame.pivot aggregates the null `on` bucket over zero rows."""


def cases():
    return [
        ("sum, null rows in two index groups", True,
         {"id": ["a", "a", "b"], "cat": ["X", None, None],
          "val": [1, 2, 3], "agg": "sum",
          "index_key": "a", "on_key": None}),
        ("sum, one null row in the selected index group", True,
         {"id": ["a", "b"], "cat": ["X", None],
          "val": [1, 5], "agg": "sum",
          "index_key": "b", "on_key": None}),
        ("first, two null rows in one index group", True,
         {"id": ["a", "a"], "cat": [None, None],
          "val": [7, 9], "agg": "first",
          "index_key": "a", "on_key": None}),
        ("sum, same shape with a non-null Y bucket", False,
         {"id": ["a", "a", "b"], "cat": ["X", "Y", "Y"],
          "val": [1, 2, 3], "agg": "sum",
          "index_key": "a", "on_key": "Y"}),
        ("sum, single-row non-null Y bucket", False,
         {"id": ["a", "b"], "cat": ["X", "Y"],
          "val": [1, 5], "agg": "sum",
          "index_key": "b", "on_key": "Y"}),
        ("first, non-null Y bucket", False,
         {"id": ["a", "a"], "cat": ["Y", "Y"],
          "val": [7, 9], "agg": "first",
          "index_key": "a", "on_key": "Y"}),
    ]


def expected(p):
    # Pivot's documented aggregations apply to the values in each (index, on)
    # group. The issue's expected behavior specifies that null is also a group
    # key, whose rows populate the output column named "null". Grouping with
    # None here implements that null-safe key equality.
    groups = {}
    for index_key, on_key, value in zip(p["id"], p["cat"], p["val"]):
        groups.setdefault((index_key, on_key), []).append(value)

    values = groups[(p["index_key"], p["on_key"])]
    if p["agg"] == "sum":
        return sum(values)
    if p["agg"] == "first":
        return values[0]
    raise ValueError(p["agg"])


def observed(p):
    import polars as pl

    df = pl.DataFrame({"id": p["id"], "cat": p["cat"], "val": p["val"]})
    out = df.pivot(
        on="cat",
        index="id",
        values="val",
        aggregate_function=p["agg"],
    )
    column = "null" if p["on_key"] is None else p["on_key"]
    ids = out["id"].to_list()
    values = out[column].to_list()
    value = values[ids.index(p["index_key"])]
    return None if value is None else int(value)
