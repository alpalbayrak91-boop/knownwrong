"""polars.scan_parquet drops four of five is_in matches for the issue's string data when n > 128."""

TARGETS = ("value3", "value32", "value64", "value33", "value100")


def cases():
    return [
        ("129 rows, just above the boundary", True, {"n": 129}),
        ("130 rows, same five-value predicate", True, {"n": 130}),
        ("134 rows, largest issue reproduction", True, {"n": 134}),
        ("128 rows, at the boundary", False, {"n": 128}),
        ("127 rows, just below the boundary", False, {"n": 127}),
        ("101 rows, all five targets present", False, {"n": 101}),
    ]


def observed(p):
    import tempfile
    import polars as pl

    with tempfile.TemporaryDirectory() as d:
        path = d + "/knownwrong_scan_parquet_is_in.parquet"
        ids = ["value%d" % i for i in range(p["n"])]
        # Build the frame from a dict of lists so that every release, including
        # very old ones, accepts the input without shape checks.
        pl.DataFrame({"id": ids, "misc": ["xyz"] * p["n"]}).write_parquet(path)
        out = (
            pl.scan_parquet(path)
            .filter(pl.col("id").is_in(list(TARGETS)))
            .collect()
        )
        return sorted(out["id"].to_list())


def expected(p):
    # is_in keeps exactly the rows whose id occurs in TARGETS. The issue states the
    # required rule: "Eager/lazy filtering should return the same results."
    ids = ["value%d" % i for i in range(p["n"])]
    targets = set(TARGETS)
    return sorted(value for value in ids if value in targets)
