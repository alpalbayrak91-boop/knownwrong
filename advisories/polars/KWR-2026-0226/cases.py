"""polars: then(None) with a struct otherwise branch nulls an all-false result."""


def cases():
    return [
        ("three rows, all-false predicate, null then, struct otherwise", True,
         {"cond": [False, False, False], "then": None,
          "otherwise": [[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]]}),
        ("two rows, all-false predicate, null then, struct otherwise", True,
         {"cond": [False, False], "then": None,
          "otherwise": [[0.5, -1.5], [2.5, 3.5]]}),
        ("four rows, all-false predicate, null then, struct otherwise", True,
         {"cond": [False, False, False, False], "then": None,
          "otherwise": [[-1.0, 0.0], [2.0, -3.0], [4.0, 5.0], [-6.0, 7.0]]}),
        ("non-null then literal avoids the struct bug", False,
         {"cond": [False, False, False], "then": 1,
          "otherwise": [[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]]}),
        ("all-false predicate, non-struct otherwise", False,
         {"cond": [False, False, False], "then": None, "otherwise": [1, 2, 3]}),
        ("mixed predicate, non-struct otherwise", False,
         {"cond": [True, False, False], "then": None, "otherwise": [10, 20, 30]}),
    ]


def expected(p):
    # Polars documents when/then/otherwise as: if the predicate is true, apply
    # then; otherwise apply otherwise. Thus every false predicate must copy the
    # corresponding otherwise value, regardless of the unused then literal.
    return [p["then"] if c else b for c, b in zip(p["cond"], p["otherwise"])]


def observed(p):
    import polars as pl

    is_struct = isinstance(p["otherwise"][0], list)
    if is_struct:
        # Build a real/imag struct column through the public DataFrame API.
        otherwise = pl.DataFrame(
            {"real": [r[0] for r in p["otherwise"]],
             "imag": [r[1] for r in p["otherwise"]]}
        ).to_struct("v")
    else:
        otherwise = pl.Series("v", p["otherwise"])
    df = pl.DataFrame({"cond": p["cond"], "v": otherwise})
    result = df.select(
        pl.when(pl.col("cond")).then(p["then"]).otherwise(pl.col("v")).alias("out")
    )["out"]
    if is_struct:
        return [
            None if row is None else [row["real"], row["imag"]]
            for row in result.to_list()
        ]
    return result.to_list()
