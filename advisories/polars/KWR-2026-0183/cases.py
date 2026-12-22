"""polars: grouped drop_nulls().tail(1) uses bad offsets when a group becomes empty."""


def cases():
    issue_letters = ["c", "c", "a", "c", "a", "b", "d"]
    return [
        ("null-only group d, issue values", True,
         {"letters": issue_letters, "nrs": [1, 2, 3, 4, 5, 6, None],
          "op": "drop_tail"}),
        ("null-only group d, scaled values", True,
         {"letters": issue_letters, "nrs": [10, 20, 30, 40, 50, 60, None],
          "op": "drop_tail"}),
        ("null-only group d, negative and zero values", True,
         {"letters": issue_letters, "nrs": [-7, 0, 11, 13, 17, 19, None],
          "op": "drop_tail"}),
        ("nulls present, but no group becomes empty", False,
         {"letters": ["a", "a", "a", "b", "b"], "nrs": [10, 20, None, 40, 50],
          "op": "drop_tail"}),
        ("plain tail keeps nulls and is unaffected", False,
         {"letters": issue_letters, "nrs": [1, 2, 3, 4, 5, 6, None],
          "op": "tail"}),
        ("drop_nulls().last() is unaffected", False,
         {"letters": issue_letters, "nrs": [1, 2, 3, 4, 5, 6, None],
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

    out = df.group_by("letters").agg(expr).sort("letters")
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
