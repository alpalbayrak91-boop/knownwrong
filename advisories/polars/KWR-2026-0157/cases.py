"""polars list.unique reads beyond boolean list rows in a multi-row column."""


def cases():
    return [
        (
            "issue reproduction",
            True,
            {
                "dtype": "bool",
                "rows": [
                    [],
                    [None],
                    [None, None],
                    [None, None, None],
                    [None, None, None, False],
                    [None, None, None, False, None],
                    [None, None, None, False, None],
                    [None, None, None, False, None, None, None],
                    [None, None, None, False, None, None, None],
                    [None, None, None, False, None, None, None, True, True],
                ],
            },
        ),
        (
            "null-only prefixes before false and true",
            True,
            {
                "dtype": "bool",
                "rows": [
                    [None],
                    [None, None],
                    [None, None, None, False],
                    [None, None, None, False, None, None, None, True, True, True],
                ],
            },
        ),
        (
            "empty row followed by null-only prefixes",
            True,
            {
                "dtype": "bool",
                "rows": [
                    [],
                    [None],
                    [None, None, None],
                    [None, None, None, False, None],
                    [None, None, None, False, None, None, None, True, True],
                ],
            },
        ),
        (
            "single null-only boolean row",
            False,
            {"dtype": "bool", "rows": [[None]]},
        ),
        (
            "no valid booleans anywhere in the column",
            False,
            {
                "dtype": "bool",
                "rows": [[None], [None, None], [None, None, None]],
            },
        ),
        (
            "each row already contains null, false and true",
            False,
            {
                "dtype": "bool",
                "rows": [
                    [None, False, True],
                    [True, False, None, False, True],
                ],
            },
        ),
        (
            "integer lists with the same null-only prefixes",
            False,
            {
                "dtype": "int",
                "rows": [
                    [None],
                    [None, None],
                    [None, None, None, 0],
                    [None, None, None, 0, None, None, None, 1, 1],
                ],
            },
        ),
    ]


def observed(p):
    import polars as pl

    # Multiple rows must be materialized together: one-row frames do not expose
    # the values beyond an individual row's bitmap slice.
    inner = pl.Boolean if p["dtype"] == "bool" else pl.Int64
    df = pl.DataFrame(
        {"list_col": p["rows"]},
        schema={"list_col": pl.List(inner)},
    )
    out = df.with_columns(
        pl.col("list_col").list.unique().alias("set_col")
    )
    return out["set_col"].to_list()


def expected(p):
    # The documented rule is "Get unique values in a list": each row is
    # deduplicated independently, with null counting as one distinct value.
    # Canonicalize as null followed by sorted non-null values; same() ignores
    # element order because maintain_order defaults to False.
    result = []
    for row in p["rows"]:
        seen = set()
        for value in row:
            seen.add(value)
        ordered = []
        if None in seen:
            ordered.append(None)
        ordered.extend(sorted(value for value in seen if value is not None))
        result.append(ordered)
    return result


def same(a, b):
    # Compare each row as a multiset: order is unspecified, but spurious or
    # duplicated elements must still make the comparison fail.
    def norm(rows):
        return [
            sorted(
                ("null",) if value is None else ("value", value)
                for value in row
            )
            for row in rows
        ]

    return norm(a) == norm(b)
