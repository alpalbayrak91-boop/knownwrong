"""polars write_parquet corrupts nested values that follow a null list with valid child data."""


def cases():
    return [
        ("null list between non-null lists", True, {"rows": ["hello", "", "world"]}),
        ("null list first, followed by two values", True, {"rows": ["", "hello", "world"]}),
        ("consecutive null lists before a value", True, {"rows": ["one", "", "", "two"]}),
        ("no null list entries", False, {"rows": ["hello", "world"]}),
        ("null list only in the last row", False, {"rows": ["hello", "world", ""]}),
        ("only trailing null list entries", False, {"rows": ["hello", "world", "", ""]}),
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
                        pl.lit("en").alias("locale"),
                        pl.col("description").alias("translation"),
                    )
                ]
            )
        )
        .alias("description")
    )
    buffer = io.BytesIO()
    out.write_parquet(buffer)
    buffer.seek(0)
    return pl.read_parquet(buffer)["description"].to_list()


def expected(p):
    # Polars documents then as "Values to return in case of the predicate being
    # true" and otherwise as "Values to return in case of the predicate being
    # false". Thus "" produces a null list and every other string produces the
    # one-element list below; a Parquet round trip must preserve those values.
    result = []
    for value in p["rows"]:
        if value == "":
            result.append(None)
        else:
            result.append([{"locale": "en", "translation": value}])
    return result
