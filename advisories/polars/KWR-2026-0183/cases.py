"""polars: grouped drop_nulls().tail(1) uses stale offsets after an empty group."""


def cases():
    # maintain_order=True makes the all-null group d precede the other groups.
    # With the default hash group order, putting d last can mask the bug.
    empty_first = ["d", "c", "c", "a", "c", "a", "b"]
    empty_last = ["c", "c", "a", "c", "a", "b", "d"]
    return [
        ("empty group first, issue values", True,
         {"letters": empty_first, "nrs": [None, 1, 2, 3, 4, 5, 6],
          "op": "drop_tail"}),
        ("empty group first, scaled values", True,
         {"letters": empty_first, "nrs": [None, 10, 20, 30, 40, 50, 60],
          "op": "drop_tail"}),
        ("empty group first, negative and zero values", True,
         {"letters": empty_first, "nrs": [None, -7, 0, 11, 13, 17, 19],
          "op": "drop_tail"}),
        ("same all-null group, but last in group order", False,
         {"letters": empty_last, "nrs": [1, 2, 3, 4, 5, 6, None],
          "op": "drop_tail"}),
        ("plain tail keeps nulls and is unaffected", False,
         {"letters": empty_first, "nrs": [None, 1, 2, 3, 4, 5, 6],
          "op": "tail"}),
        ("drop_nulls().last() is unaffected", False,
         {"letters": empty_first, "nrs": [None, 1, 2, 3, 4, 5, 6],
          "op": "last"}),
    ]


def observed(p):
    import polars as pl

    df = pl.DataFrame({"letters": p["letters"], "nrs": p["nrs"]})
    expr = pl.col("nrs")
    if p["op"] == "drop_tail":
        expr = expr.drop_nulls().tail(1)
    elif p["op"] == "tail":
        expr = expr.tail(1)
    else:
        expr = expr.drop_nulls().last()

    out = (
        df.group_by("letters", maintain_order=True)
        .agg(expr)
        .sort("letters")
    )
    return [out["letters"].to_list(), out["nrs"].to_list()]


def expected(p):
    # drop_nulls() is documented to "Drop all null values". tail(1) then
    # returns a one-element list containing the last remaining value, or an
    # empty list for an empty group. Plain tail(1) does not remove nulls.
    groups = {}
    for letter, value in zip(p["letters"], p["nrs"]):
        groups.setdefault(letter, []).append(value)

    letters = sorted(groups)
    if p["op"] == "tail":
        values = [groups[letter][-1:] for letter in letters]
    else:
        nonnull = {
            letter: [value for value in groups[letter] if value is not None]
            for letter in letters
        }
        if p["op"] == "drop_tail":
            values = [nonnull[letter][-1:] for letter in letters]
        else:
            # last() returns a scalar; an empty aggregated group yields null.
            values = [
                nonnull[letter][-1] if nonnull[letter] else None
                for letter in letters
            ]
    return [letters, values]
