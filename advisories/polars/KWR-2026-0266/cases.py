"""A lazy null filter is pushed past unnest when the struct and value field share a name."""


def cases():
    return [
        ("name collision, one null", True,
         {"values": [1, 1, None, 2, 3], "struct": "a"}),
        ("name collision, several nulls", True,
         {"values": [5, None, 5, 7, None, 7, None], "struct": "a"}),
        ("name collision, strings and nulls", True,
         {"values": ["x", None, "x", "y", None], "struct": "a"}),
        ("distinct struct name, one null", False,
         {"values": [1, 1, None, 2, 3], "struct": "stats"}),
        ("distinct struct name, several nulls", False,
         {"values": [5, None, 5, 7, None, 7, None], "struct": "stats"}),
        ("distinct struct name, strings and nulls", False,
         {"values": ["x", None, "x", "y", None], "struct": "stats"}),
    ]


def observed(p):
    import polars as pl

    counts = pl.col("a").value_counts()
    if p["struct"] != "a":
        counts = counts.alias(p["struct"])
    # DataFrame(...).lazy() also works on releases whose LazyFrame constructor
    # did not yet accept a dict. Read counts by position because older releases
    # call the second unnested field "counts" rather than "count".
    lf = (
        pl.DataFrame({"a": p["values"]})
        .lazy()
        .select(counts)
        .unnest(p["struct"])
    )
    out = lf.filter(pl.col("a").is_null()).collect()
    return [int(row[1]) for row in out.rows()]


def expected(p):
    # value_counts() emits one struct per distinct value, including the null
    # group, containing that value and its multiplicity. After unnesting, the
    # null test keeps exactly that group, so compute its multiplicity directly.
    n = sum(1 for value in p["values"] if value is None)
    return [n] if n > 0 else []
