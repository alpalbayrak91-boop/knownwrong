"""polars write_parquet corrupts nested values that follow a null list with valid child data."""


def cases():
    return [
        ("null list between non-null lists", True, {"rows": ["hello", "", "world"]}),
        ("null list first, followed by two values", True, {"rows": ["", "hello", "world"]}),
        ("consecutive null lists before a value", True, {"rows": ["one", "", "", "two"]}),
        ("no null list entries", False, {"rows": ["hello", "world"]}),
        ("whitespace does not create a null list", False, {"rows": ["hello", " ", "world"]}),
        ("no null list entries, four rows", False, {"rows": ["alpha", "beta", "gamma", "delta"]}),
    ]


def observed(p):
    import io
    import polars as pl

    df = pl.DataFrame({"description": p["rows"]})
    out = df.select(
        pl.when(pl.col("description") == "")
        .then(pl.lit(None))
        .otherwise(
            pl.concat_list(
                [
                    pl.struct(
                        [
                            pl.lit("en").alias("locale"),
                            pl.col("description").alias("translation"),
                        ]
                    )
                ]
            )
        )
        .alias("description")
    )
    buffer = io.BytesIO()
    out.write_parquet(buffer)
    buffer.seek(0)
    values = pl.read_parquet(buffer)["description"].to_list()

    # The empty-string rows create the nested-null writer state. Inspect only
    # the rows that must be non-null, isolating corruption of their values from
    # differences in how older releases encode the null list itself.
    return [
        value
        for value, source in zip(values, p["rows"])
        if source != ""
    ]


def expected(p):
    # Polars documents then as "Values to return in case of the predicate being
    # true" and otherwise as "Values to return in case of the predicate being
    # false". Thus every non-empty source string produces the one-element list
    # below, and a Parquet round trip must preserve its child values.
    return [
        [{"locale": "en", "translation": value}]
        for value in p["rows"]
        if value != ""
    ]
