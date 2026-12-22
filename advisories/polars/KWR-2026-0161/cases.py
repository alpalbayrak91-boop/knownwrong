"""polars#26429: lazy unique().tail(n) mis-slices groups when n exceeds the distinct count."""


def cases():
    return [
        ("five distinct values, tail(10)", True, {"rows": [1, 2, 3, 4, 5], "n": 10}),
        ("duplicates, three distinct values, tail(10)", True, {"rows": [1, 1, 2, 2, 3], "n": 10}),
        ("three distinct values, tail(4)", True, {"rows": [7, 7, 8, 9], "n": 4}),
        ("tail(5) equals five distinct values", False, {"rows": [1, 2, 3, 4, 5], "n": 5}),
        ("duplicates, tail(3) equals three distinct values", False, {"rows": [1, 1, 2, 2, 3], "n": 3}),
        ("other values, tail(3) equals three distinct values", False, {"rows": [7, 7, 8, 9], "n": 3}),
    ]


def observed(p):
    import io

    import polars as pl

    def values(out):
        return sorted(int(v) for v in out["x"].to_list())

    # Exercise both public engines and the original Parquet-scan plan. The
    # grouped-distinct implementation selected for these sources differs by
    # release; every execution of this query has the same correct result.
    base = pl.LazyFrame({"x": p["rows"]})
    in_memory = values(
        base.unique().tail(p["n"]).collect(engine="in-memory")
    )
    streaming = values(
        base.unique().tail(p["n"]).collect(engine="streaming")
    )

    buf = io.BytesIO()
    pl.DataFrame({"x": p["rows"]}).write_parquet(buf)
    buf.seek(0)
    scanned = values(
        pl.scan_parquet(buf).unique().tail(p["n"]).collect()
    )
    return [in_memory, streaming, scanned]


def expected(p):
    # tail(n) is documented to "Return the last n rows"; when n >= height,
    # that is the entire frame. unique() leaves one row per distinct x. Every
    # case has n >= the distinct count, and unique() does not guarantee order,
    # so each execution must produce the sorted distinct values.
    want = sorted(set(p["rows"]))
    return [want, list(want), list(want)]
