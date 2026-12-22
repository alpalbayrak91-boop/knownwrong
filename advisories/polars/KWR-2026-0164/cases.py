"""Polars pushes a filter on an overwritten window partition key below with_columns."""


def cases():
    original = {
        "group": ["a", "a", "b", "b"],
        "value": [10, 1, 100, -20],
        "row_id": [0, 1, 2, 3],
    }
    return [
        ("overwrite partition key and filter for its new value", True,
         dict(original, overwrite="group", replacement="x",
              filter_column="group", filter_value="x")),
        ("overwrite partition key with different groups and sums", True,
         {"group": ["u", "v", "u", "v", "v"],
          "value": [2, 3, 5, 7, 11],
          "row_id": [0, 1, 2, 3, 4],
          "overwrite": "group", "replacement": "y",
          "filter_column": "group", "filter_value": "y"}),
        ("filter for an old key after overwriting the partition key", True,
         dict(original, overwrite="group", replacement="x",
              filter_column="group", filter_value="a")),
        ("near miss: partition key is not overwritten", False,
         dict(original, overwrite=None, replacement=None,
              filter_column="group", filter_value="a")),
        ("near miss: filter uses row_id, not the overwritten key", False,
         dict(original, overwrite="group", replacement="x",
              filter_column="row_id", filter_value=2)),
        ("near miss: value, not the partition key, is overwritten", False,
         dict(original, overwrite="value", replacement=999,
              filter_column="group", filter_value="b")),
    ]


def observed(p):
    import polars as pl

    df = pl.DataFrame({
        "group": p["group"],
        "value": p["value"],
        "row_id": p["row_id"],
    })
    exprs = [pl.col("value").sum().over("group").alias("group_sum")]
    if p["overwrite"] is not None:
        exprs.append(pl.lit(p["replacement"]).alias(p["overwrite"]))

    q = (
        df.lazy()
        .with_columns(exprs)
        .filter(pl.col(p["filter_column"]) == p["filter_value"])
        .select(["row_id", "group", "value", "group_sum"])
    )
    out = q.collect()
    return [[int(r[0]), str(r[1]), int(r[2]), int(r[3])] for r in out.iter_rows()]


def expected(p):
    # Window sums use the input group and value columns. Polars' required rule is that
    # "The subsequent filter must observe the output of with_columns", so apply any
    # overwrite before testing the filter; surviving rows retain their input order.
    sums = {}
    for group, value in zip(p["group"], p["value"]):
        sums[group] = sums.get(group, 0) + value

    rows = []
    for row_id, group, value in zip(p["row_id"], p["group"], p["value"]):
        final_group = p["replacement"] if p["overwrite"] == "group" else group
        final_value = p["replacement"] if p["overwrite"] == "value" else value
        output_values = {
            "row_id": row_id,
            "group": final_group,
            "value": final_value,
        }
        if output_values[p["filter_column"]] == p["filter_value"]:
            rows.append([row_id, final_group, final_value, sums[group]])
    return rows
