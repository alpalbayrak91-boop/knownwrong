"""Misordered multi-page Parquet string statistics can prune away empty strings."""


def _uris(p):
    # Unique, equally long values avoid prefix comparisons among the non-empty
    # values. The two large non-empty sections guarantee data pages on both
    # sides of the empty strings.
    values = [
        ("%05d:" % i) + p["fill"] * p["width"]
        for i in range(p["n"])
    ]
    cut = len(values) // 2
    return values[:cut] + [""] * p["empty"] + values[cut:]


def _write_parquet(uris, page_size):
    import os
    import tempfile

    import polars as pl

    path = os.path.join(tempfile.mkdtemp(), "data.parquet")
    pl.DataFrame(
        {"URI": uris, "REMARK": ["NO URI"] * len(uris)}
    ).write_parquet(
        path,
        compression="uncompressed",
        statistics=True,
        row_group_size=len(uris),
        data_page_size=page_size,
    )
    return path


def cases():
    return [
        ("empty strings between non-empty data pages", True,
         {"n": 10000, "width": 384, "empty": 1000, "fill": "x",
          "page_size": 65536, "use_statistics": True, "query_last": False}),
        ("larger pages and another non-empty value layout", True,
         {"n": 9000, "width": 512, "empty": 777, "fill": "A",
          "page_size": 131072, "use_statistics": True, "query_last": False}),
        ("a single empty string in an interior page", True,
         {"n": 12000, "width": 320, "empty": 1, "fill": "0",
          "page_size": 32768, "use_statistics": True, "query_last": False}),
        ("same values but only one data page", False,
         {"n": 10000, "width": 384, "empty": 1000, "fill": "x",
          "page_size": 16777216, "use_statistics": True, "query_last": False}),
        ("same pages but statistics-based pruning disabled", False,
         {"n": 10000, "width": 384, "empty": 1000, "fill": "x",
          "page_size": 65536, "use_statistics": False, "query_last": False}),
        ("multiple pages with no empty or prefix-related values", False,
         {"n": 10000, "width": 384, "empty": 0, "fill": "x",
          "page_size": 65536, "use_statistics": True, "query_last": True}),
    ]


def observed(p):
    import polars as pl

    uris = _uris(p)
    target = uris[-1] if p["query_last"] else ""
    path = _write_parquet(uris, p["page_size"])
    lf = pl.scan_parquet(path, use_statistics=p["use_statistics"])
    out = lf.filter(pl.col("URI") == target).collect()
    return int(out.height)


def expected(p):
    uris = _uris(p)
    target = uris[-1] if p["query_last"] else ""
    # Documented filter rule: "Rows where the predicate evaluates to True are
    # kept; rows where it evaluates to False or null are dropped." Equality
    # with "" is ordinary string equality, not a missing-value test.
    return sum(1 for uri in uris if uri == target)
