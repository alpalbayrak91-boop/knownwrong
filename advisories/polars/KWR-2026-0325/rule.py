import random


def sample(rng: random.Random):
    n = rng.randint(1, 5)
    a = [rng.choice([1, 2, 5, None]) for _ in range(n)]
    b = [rng.randint(0, 10) for _ in range(n)]
    source = rng.choice(["csv", "parquet", "ipc", "ndjson", "eager", "eager"])
    api = rng.choice(["lazy", "sql_ctx", "lf_sql"])
    alias = rng.choice(["x", "total_rows", "n", "len", "len"])
    filtered = rng.choice([False, False, True])
    return {"rows": {"a": a, "b": b}, "alias": alias, "source": source, "api": api, "filtered": filtered}


def applies(p):
    return p["source"] != "eager" and not p["filtered"] and p["alias"] != "len"


def workaround(p):
    import os
    import tempfile
    import polars as pl

    with tempfile.TemporaryDirectory() as directory:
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
        if p["filtered"]:
            lf = lf.filter(pl.col("a").is_not_null())
        alias = p["alias"]
        if p["api"] == "lazy":
            q = lf.select(pl.len().alias(alias))
        elif p["api"] == "lf_sql":
            q = lf.sql(f"SELECT COUNT(*) AS {alias} FROM self")
        else:
            ctx = pl.SQLContext()
            ctx.register("t", lf)
            q = ctx.execute(f"SELECT COUNT(*) AS {alias} FROM t")
        promised = str(q.collect_schema().names()[0])
        out = q.collect()
        if out.columns[0] != alias:
            out = out.rename({out.columns[0]: alias})
        return [promised, str(out.columns[0])]
