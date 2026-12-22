"""polars #11050: fill_null on a joined concat_str column projects the fallback column."""


def cases():
    return [
        ("joined string, fallback int, alias a", True,
         {"a": [0], "repr": ["Zero"], "fallback": [0], "alias": "a"}),
        ("joined string, fallback int, alias x", True,
         {"a": [1, 2], "repr": ["One", "Two"], "fallback": [1, 2], "alias": "x"}),
        ("joined string, fallback int, alias a, two rows", True,
         {"a": [3, 4], "repr": ["Three", "Four"], "fallback": [3, 4], "alias": "a"}),
        ("fallback already Utf8", False,
         {"a": [0], "repr": ["Zero"], "fallback": ["0"], "alias": "a"}),
        ("fallback is the string column itself", False,
         {"a": [0], "repr": ["Zero"], "fallback": ["0 - Zero"], "alias": "a"}),
        ("fallback is a different string column", False,
         {"a": [0], "repr": ["Zero"], "fallback": ["fallback"], "alias": "a"}),
    ]


def observed(p):
    import polars as pl

    table = pl.LazyFrame({"a": p["a"]})
    decoding = (
        pl.LazyFrame({"a": p["a"], "repr": p["repr"]})
        .select("a", pl.concat_str(["a", "repr"], separator=" - ").alias("a_repr"))
    )
    fallback = pl.LazyFrame({"a": p["a"], "fb": p["fallback"]})
    out = (
        table
        .join(decoding, on="a")
        .join(fallback, on="a")
        .select(pl.col("a_repr").fill_null(pl.col("fb")).alias(p["alias"]))
        .collect()
    )
    return out[p["alias"]].to_list()


def expected(p):
    # The joined column a_repr is never null (concat_str of non-null values), so
    # fill_null must return a_repr itself: "<a> - <repr>" for every row.
    return ["%s - %s" % (a, r) for a, r in zip(p["a"], p["repr"])]
