"""polars.DataFrame.join_where drops rows when an equality predicate compares a column to a literal."""


def cases():
    left = {"id": [1, 2, 3], "value_left": [10, 20, 30], "flag": [1, 0, 1]}
    right = {"id": [1, 2, 3], "value_right": [5, 5, 25], "flag": [1, 0, 1]}
    left4 = {
        "id": [1, 2, 3, 4],
        "value_left": [10, 20, 30, 40],
        "flag": [1, 0, 1, 0],
    }
    right4 = {
        "id": [1, 2, 3, 4],
        "value_right": [5, 5, 25, 35],
        "flag": [1, 0, 1, 0],
    }
    return [
        ("equality to literal 1", True,
         {"left": left, "right": right, "op": "eq", "literal": 1}),
        ("equality to literal 0", True,
         {"left": left, "right": right, "op": "eq", "literal": 0}),
        ("equality to literal 1, other data", True,
         {"left": left4, "right": right4, "op": "eq", "literal": 1}),
        ("greater-than literal 0", False,
         {"left": left, "right": right, "op": "gt", "literal": 0}),
        ("equality to a column containing literal 1", False,
         {"left": left, "right": right, "op": "eq_column", "literal": 1}),
        ("greater-than literal 0, other data", False,
         {"left": left4, "right": right4, "op": "gt", "literal": 0}),
    ]


def observed(p):
    import polars as pl

    left = pl.DataFrame(p["left"])
    right = pl.DataFrame(p["right"])
    flag_right = pl.col("flag_right").cast(pl.Int32)

    if p["op"] == "eq":
        cond = flag_right == p["literal"]
    elif p["op"] == "gt":
        cond = flag_right > p["literal"]
    else:
        # The workaround: expand the scalar into a left-hand column first.
        left = left.with_columns(pl.lit(p["literal"]).alias("literal_test"))
        cond = flag_right == pl.col("literal_test")

    out = left.join_where(
        right,
        pl.col("value_left") > pl.col("value_right"),
        cond,
    )
    pairs = sorted(zip(out["id"].to_list(), out["id_right"].to_list()))
    return [list(pair) for pair in pairs]


def expected(p):
    # Documented rule: "The joined table will contain all combinations of rows
    # from the left and right tables that satisfy the predicates." Evaluate that
    # rule directly as a filtered cross join. Expanding the literal into a column
    # does not change its value, so eq_column has the same reference as eq.
    left, right = p["left"], p["right"]
    pairs = []
    for i in range(len(left["id"])):
        for j in range(len(right["id"])):
            if not left["value_left"][i] > right["value_right"][j]:
                continue
            flag_right = right["flag"][j]
            if p["op"] == "gt":
                ok = flag_right > p["literal"]
            else:
                ok = flag_right == p["literal"]
            if ok:
                pairs.append([left["id"][i], right["id"][j]])
    return sorted(pairs)
