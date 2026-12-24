"""polars write_parquet shifts hidden child values from null lists into later non-null list rows."""


def cases():
    return [
        ("list of struct, null list in middle", True,
         {"kind": "struct", "rows": ["hello", "", "world"], "direct": False}),
        ("list of struct, null list first", True,
         {"kind": "struct", "rows": ["", "hello", "world"], "direct": False}),
        ("list of int, null list in middle", True,
         {"kind": "int", "rows": [10, 0, 20], "direct": False}),
        ("list of str, null list in middle", True,
         {"kind": "str", "rows": ["hello", "", "world"], "direct": False}),
        ("list of struct, no null list", False,
         {"kind": "struct", "rows": ["hello", "world"], "direct": False}),
        ("list of struct, null list is last", False,
         {"kind": "struct", "rows": ["hello", "world", ""], "direct": False}),
        ("list of struct, direct None literal", False,
         {"kind": "struct", "rows": ["hello", "", "world"], "direct": True}),
    ]


def _make_df(p):
    import polars as pl

    kind = p["kind"]
    rows = p["rows"]
    if len(rows) == 0:
        if kind == "int":
            return pl.DataFrame({"d": pl.Series([], dtype=pl.List(pl.Int64))})
        if kind == "str":
            return pl.DataFrame({"d": pl.Series([], dtype=pl.List(pl.String))})
        return pl.DataFrame(
            {"d": pl.Series([], dtype=pl.List(pl.Struct({"locale": pl.String, "translation": pl.String})))}
        )

    if kind == "int":
        if p["direct"]:
            vals = [None if v == 0 else [v] for v in rows]
            return pl.DataFrame({"d": vals})
        df = pl.DataFrame({"d": rows})
        return df.select(
            pl.when(pl.col("d") == 0).then(pl.lit(None)).otherwise(pl.concat_list([pl.col("d")])).alias("d")
        )
    if kind == "str":
        if p["direct"]:
            vals = [None if v == "" else [v] for v in rows]
            return pl.DataFrame({"d": vals})
        df = pl.DataFrame({"d": rows})
        return df.select(
            pl.when(pl.col("d") == "").then(pl.lit(None)).otherwise(pl.concat_list([pl.col("d")])).alias("d")
        )
    if p["direct"]:
        vals = [None if v == "" else [{"locale": "en", "translation": v}] for v in rows]
        return pl.DataFrame({"d": vals})
    df = pl.DataFrame({"d": rows})
    return df.select(
        pl.when(pl.col("d") == "")
        .then(pl.lit(None))
        .otherwise(
            pl.concat_list([pl.struct([pl.lit("en").alias("locale"), pl.col("d").alias("translation")])])
        )
        .alias("d")
    )


def observed(p):
    import io
    import polars as pl

    out = _make_df(p)
    buf = io.BytesIO()
    out.write_parquet(buf)
    buf.seek(0)
    values = pl.read_parquet(buf)["d"].to_list()
    sentinel = 0 if p["kind"] == "int" else ""
    return [val for val, src in zip(values, p["rows"]) if src != sentinel]


def expected(p):
    if p["kind"] == "int":
        return [[v] for v in p["rows"] if v != 0]
    if p["kind"] == "str":
        return [[v] for v in p["rows"] if v != ""]
    return [[{"locale": "en", "translation": v}] for v in p["rows"] if v != ""]
