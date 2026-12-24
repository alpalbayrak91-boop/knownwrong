"""polars DataFrame.pivot and LazyFrame.pivot aggregate the null `on` bucket over zero rows."""

import statistics


def _col_name(on_key, on_dtype, multi_on):
    if on_key is None:
        return "null"
    if multi_on:
        if on_dtype == "str":
            return '{"%s","p"}' % on_key
        if on_dtype == "bool":
            return '{%s,"p"}' % ("true" if on_key else "false")
        return '{%s,"p"}' % on_key
    if on_dtype == "bool":
        return "true" if on_key else "false"
    return str(on_key)


def cases():
    return [
        ("sum, single on, null rows in two index groups", True,
         {"id": ["a", "a", "b"], "cat": ["X", None, None], "val": [1, 2, 3],
          "agg": "sum", "index_key": "a", "on_key": None, "on_dtype": "str", "multi_on": False, "lazy": False}),
        ("first, single on, LazyFrame.pivot", True,
         {"id": ["a", "a"], "cat": [None, None], "val": [7, 9],
          "agg": "first", "index_key": "a", "on_key": None, "on_dtype": "str", "multi_on": False, "lazy": True}),
        ("sum, multi on=[c1, c2], null bucket", True,
         {"id": ["a", "a", "b"], "cat": ["X", None, None], "val": [1, 2, 3],
          "agg": "sum", "index_key": "a", "on_key": None, "on_dtype": "str", "multi_on": True, "lazy": False}),
        ("median, Boolean on, null bucket", True,
         {"id": ["a", "a", "b"], "cat": [True, None, None], "val": [2, 8, 5],
          "agg": "median", "index_key": "a", "on_key": None, "on_dtype": "bool", "multi_on": False, "lazy": False}),
        ("agg=None, Int64 on, null bucket", True,
         {"id": ["a", "b"], "cat": [1, None], "val": [4, 9],
          "agg": None, "index_key": "b", "on_key": None, "on_dtype": "i64", "multi_on": False, "lazy": False}),
        ("sum, non-null Y bucket", False,
         {"id": ["a", "a", "b"], "cat": ["X", "Y", "Y"], "val": [1, 2, 3],
          "agg": "sum", "index_key": "a", "on_key": "Y", "on_dtype": "str", "multi_on": False, "lazy": False}),
        ("first, non-null Y bucket, LazyFrame", False,
         {"id": ["a", "a"], "cat": ["Y", "Y"], "val": [7, 9],
          "agg": "first", "index_key": "a", "on_key": "Y", "on_dtype": "str", "multi_on": False, "lazy": True}),
        ("sum, multi on, non-null Y bucket", False,
         {"id": ["a", "a", "b"], "cat": ["X", "Y", "Y"], "val": [1, 2, 3],
          "agg": "sum", "index_key": "a", "on_key": "Y", "on_dtype": "str", "multi_on": True, "lazy": False}),
    ]


def expected(p):
    groups = {}
    for index_key, on_key, value in zip(p["id"], p["cat"], p["val"]):
        groups.setdefault((index_key, on_key), []).append(value)

    values = groups.get((p["index_key"], p["on_key"]), [])
    agg = p["agg"]
    if agg == "sum":
        return sum(values)
    if agg == "len":
        return len(values)
    if not values:
        return None
    if agg == "first" or agg is None:
        return values[0]
    if agg == "last":
        return values[-1]
    if agg == "min":
        return min(values)
    if agg == "max":
        return max(values)
    if agg == "mean":
        return float(sum(values) / len(values))
    if agg == "median":
        return float(statistics.median(values))
    raise ValueError(agg)


def observed(p):
    import polars as pl

    on_dtype = p.get("on_dtype", "str")
    cat_dtype = {"str": pl.String, "i64": pl.Int64, "bool": pl.Boolean}[on_dtype]
    multi_on = p.get("multi_on", False)
    if multi_on:
        df = pl.DataFrame(
            {"id": p["id"], "c1": p["cat"], "c2": ["p"] * len(p["id"]), "val": p["val"]},
            schema={"id": pl.String, "c1": cat_dtype, "c2": pl.String, "val": pl.Int64},
        )
        if p.get("lazy", False):
            pairs = list(dict.fromkeys((c, "p") for c in p["cat"]))
            on_df = pl.DataFrame(
                {"c1": [x[0] for x in pairs], "c2": [x[1] for x in pairs]},
                schema={"c1": cat_dtype, "c2": pl.String},
            )
            out = df.lazy().pivot(
                on=["c1", "c2"], on_columns=on_df, index="id", values="val",
                aggregate_function=p["agg"], maintain_order=True,
            ).collect()
        else:
            out = df.pivot(
                on=["c1", "c2"], index="id", values="val",
                aggregate_function=p["agg"], maintain_order=True,
            )
    else:
        df = pl.DataFrame(
            {"id": p["id"], "cat": p["cat"], "val": p["val"]},
            schema={"id": pl.String, "cat": cat_dtype, "val": pl.Int64},
        )
        if p.get("lazy", False):
            on_cols = pl.Series("cat", list(dict.fromkeys(p["cat"])), dtype=cat_dtype)
            out = df.lazy().pivot(
                on="cat", on_columns=on_cols, index="id", values="val",
                aggregate_function=p["agg"], maintain_order=True,
            ).collect()
        else:
            out = df.pivot(
                on="cat", index="id", values="val",
                aggregate_function=p["agg"], maintain_order=True,
            )

    col = _col_name(p["on_key"], on_dtype, multi_on)
    ids = out["id"].to_list()
    value = out[col].to_list()[ids.index(p["index_key"])]
    if value is None:
        return None
    return float(value) if p["agg"] in ("mean", "median") else int(value)
