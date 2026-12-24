"""Unfiltered file scans drop aliases on pl.len() / SQL COUNT(*); compare column labels."""


def cases():
    rows = {"a": [1, 4, 7], "b": [2, 5, 8]}
    rows_null = {"a": [4, None, 9], "b": [1, 2, 3]}
    return [
        ("scan_csv + pl.len().alias", True,
         {"rows": rows, "alias": "x", "source": "csv", "api": "lazy", "filtered": False}),
        ("scan_parquet + SQL COUNT(*) AS", True,
         {"rows": rows_null, "alias": "total_rows", "source": "parquet", "api": "sql_ctx", "filtered": False}),
        ("scan_ipc + lf.sql COUNT(*) AS", True,
         {"rows": rows, "alias": "n", "source": "ipc", "api": "lf_sql", "filtered": False}),
        ("scan_ndjson + pl.len().alias", True,
         {"rows": rows, "alias": "cnt", "source": "ndjson", "api": "lazy", "filtered": False}),
        ("eager DataFrame.lazy()", False,
         {"rows": rows, "alias": "x", "source": "eager", "api": "lazy", "filtered": False}),
        ("scan_csv with filter", False,
         {"rows": rows, "alias": "x", "source": "csv", "api": "lazy", "filtered": True}),
        ("scan_csv with alias 'len'", False,
         {"rows": rows, "alias": "len", "source": "csv", "api": "sql_ctx", "filtered": False}),
    ]


def _make_lf(p, directory):
    import os
    import polars as pl

    df = pl.DataFrame(p["rows"])
    src = p["source"]
    if src == "eager":
        lf = df.lazy()
    elif src == "csv":
        path = os.path.join(directory, "data.csv")
        df.write_csv(path)
        lf = pl.scan_csv(path)
    elif src == "parquet":
        path = os.path.join(directory, "data.parquet")
        df.write_parquet(path)
        lf = pl.scan_parquet(path)
    elif src == "ipc":
        path = os.path.join(directory, "data.ipc")
        df.write_ipc(path)
        lf = pl.scan_ipc(path)
    else:
        path = os.path.join(directory, "data.ndjson")
        df.write_ndjson(path)
        lf = pl.scan_ndjson(path)
    if p.get("filtered"):
        lf = lf.filter(pl.col("a").is_not_null())
    return lf


def observed(p):
    import tempfile
    import polars as pl

    with tempfile.TemporaryDirectory() as directory:
        lf = _make_lf(p, directory)
        alias = p["alias"]
        api = p["api"]
        if api == "lazy":
            q = lf.select(pl.len().alias(alias))
        elif api == "lf_sql":
            q = lf.sql(f"SELECT COUNT(*) AS {alias} FROM self")
        else:
            ctx = pl.SQLContext()
            ctx.register("t", lf)
            q = ctx.execute(f"SELECT COUNT(*) AS {alias} FROM t")
        return [str(q.collect_schema().names()[0]), str(q.collect().columns[0])]


def expected(p):
    return [p["alias"], p["alias"]]
