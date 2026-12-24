"""Condition and workaround rule for KWR-2026-0322."""


def _build_data(p):
    n = p.get("n", 200)
    layout = p["layout"]
    if layout == "min_empty":
        vals = [f"m{i:04d}:" + "x" * 58 for i in range(n)] + [""] * p.get("count", 5)
        target = ""
    elif layout == "min_prefix":
        vals = [f"ab{i:04d}:" + "z" * 57 for i in range(n)] + ["ab"] * p.get("count", 5)
        target = "ab"
    elif layout == "max_ext":
        p1 = [f"a{i:04d}:" + "x" * 58 for i in range(n - 1)] + ["z0199"]
        p2 = [f"b{i:04d}:" + "x" * 58 for i in range(80)] + ["z0199_ext"] * p.get("count", 3)
        vals = p1 + p2
        target = "z0199_ext"
    elif layout == "min_first":
        vals = [""] * p.get("count", 5) + [f"m{i:04d}:" + "x" * 58 for i in range(n)]
        target = ""
    elif layout == "max_first":
        p2 = [f"b{i:04d}:" + "x" * 58 for i in range(80)] + ["z0199_ext"] * p.get("count", 3)
        p1 = [f"a{i:04d}:" + "x" * 58 for i in range(n - 1)] + ["z0199"]
        vals = p2 + p1
        target = "z0199_ext"
    else:
        vals = [f"b{i:04d}:" + "x" * 58 for i in range(120)] + [
            f"a{i:04d}:" + "x" * 58 for i in range(120)
        ]
        target = vals[-1]
    return vals, target


def sample(rng):
    layout = rng.choice([
        "min_empty", "min_prefix", "max_ext",
        "min_first", "max_first", "no_prefix",
    ])
    if layout in ("min_empty", "min_prefix", "min_first"):
        op = rng.choice(["==", "<=", "<"])
    elif layout in ("max_ext", "max_first"):
        op = rng.choice(["==", ">=", ">"])
    else:
        op = rng.choice(["==", "<=", ">="])
    return {
        "layout": layout,
        "op": op,
        "binary": rng.choice([False, False, True]),
        "page_size": rng.choice([4096, 4096, 8192, 1048576]),
        "write_stats": rng.choice([True, True, True, False]),
        "use_stats": rng.choice([True, True, False]),
        "pushdown": rng.choice([True, True, True, False]),
        "count": rng.randint(1, 6),
    }


def applies(p):
    return (
        p["layout"] in ("min_empty", "min_prefix", "max_ext")
        and p["page_size"] < 100000
        and p["write_stats"]
        and p["use_stats"]
        and p["pushdown"]
    )


def workaround(p):
    import os
    import tempfile
    import polars as pl

    vals, target = _build_data(p)
    if p["binary"]:
        vals = [v.encode() for v in vals]
        target = target.encode()

    with tempfile.TemporaryDirectory() as d:
        path = os.path.join(d, "data.parquet")
        pl.DataFrame({"s": vals}).write_parquet(
            path,
            compression="uncompressed",
            statistics=p["write_stats"],
            row_group_size=len(vals),
            data_page_size=p["page_size"],
        )
        lf = pl.scan_parquet(path, use_statistics=False)
        op = p["op"]
        if op == "==":
            lf = lf.filter(pl.col("s") == target)
        elif op == "<=":
            lf = lf.filter(pl.col("s") <= target)
        elif op == ">=":
            lf = lf.filter(pl.col("s") >= target)
        elif op == "<":
            lf = lf.filter(pl.col("s") < (target + (b"0" if p["binary"] else "0")))
        elif op == ">":
            bound = b"z0199" if p["binary"] else "z0199"
            lf = lf.filter(pl.col("s") > bound)
        return int(lf.collect(predicate_pushdown=p["pushdown"]).height)
