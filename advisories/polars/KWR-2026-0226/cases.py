"""polars: then(None) with a struct otherwise branch nulls rows where the predicate is false."""


def cases():
    return [
        ("all-false predicate, null then, struct otherwise", True,
         {"cond": [False, False, False], "then": None,
          "otherwise": [[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]]}),
        ("two rows, all-false predicate, struct otherwise", True,
         {"cond": [False, False], "then": None,
          "otherwise": [[0.5, -1.5], [2.5, 3.5]]}),
        ("mixed predicate, null then, struct otherwise", True,
         {"cond": [True, False, False], "then": None,
          "otherwise": [[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]]}),
        ("non-null then literal avoids the struct bug", False,
         {"cond": [False, False, False], "then": 1,
          "otherwise": [[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]]}),
        ("all-false predicate, non-struct otherwise", False,
         {"cond": [False, False, False], "then": None, "otherwise": [1, 2, 3]}),
        ("mixed predicate, non-struct otherwise", False,
         {"cond": [True, False, False], "then": None, "otherwise": [10, 20, 30]}),
    ]


def expected(p):
    # Documented rule: "If the predicate evaluates to true, the then expression is
    # applied; otherwise, the otherwise expression is applied." Thus every false
    # predicate must copy the corresponding otherwise value, regardless of then's value.
    return [p["then"] if c else b for c, b in zip(p["cond"], p["otherwise"])]


def observed(p):
    import polars as pl

    is_struct = isinstance(p["otherwise"][0], list)
    if is_struct:
        # Construct real/imag structs through the same public Array conversion as the report.
        otherwise = pl.Series("v", p["otherwise"]).cast(pl.Array(pl.Float64, 2)).arr.to_struct(
            fields=["real", "imag"]
        )
    else:
        otherwise = pl.Series("v", p["otherwise"])
    df = pl.DataFrame({"cond": p["cond"], "v": otherwise})
    result = df.select(
        pl.when(pl.col("cond")).then(p["then"]).otherwise(pl.col("v")).alias("out")
    )["out"]
    if is_struct:
        return [None if row is None else [row["real"], row["imag"]] for row in result.to_list()]
    return result.to_list()
