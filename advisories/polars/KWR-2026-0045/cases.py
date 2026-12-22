"""polars streaming unique returns 2147483647 for a negative expression derived from a UInt32 column."""


def cases():
    return [
        ("u32 * -2, streaming", True, {"u": [1, 2], "k": -2, "engine": "streaming"}),
        ("u32 * -3, streaming", True, {"u": [5, 7], "k": -3, "engine": "streaming"}),
        ("u32 * -1, streaming", True, {"u": [10, 20], "k": -1, "engine": "streaming"}),
        ("u32 * -2, auto", False, {"u": [1, 2], "k": -2, "engine": "auto"}),
        ("u32 * +2, streaming", False, {"u": [1, 2], "k": 2, "engine": "streaming"}),
        ("i32 * -2, streaming", False, {"u": [1, 2], "k": -2, "engine": "streaming", "dtype": "Int32"}),
    ]


def observed(p):
    import polars as pl

    dtype = pl.Int32 if p.get("dtype") == "Int32" else pl.UInt32
    lf = (
        pl.DataFrame({"s": ["a", "b"], "u": pl.Series(p["u"], dtype=dtype)})
        .lazy()
        .with_columns((pl.col("u") * p["k"]).alias("x"))
        .unique(subset=["s", "u", "x"], maintain_order=False)
    )
    df = lf.collect(engine=p["engine"]).sort("s")
    return [int(v) for v in df["x"].to_list()]


def expected(p):
    # Plain integer arithmetic: the derived column is u * k, and unique over the full row
    # keeps both rows because the "s" labels differ. No library needed.
    return [u * p["k"] for u in p["u"]]
