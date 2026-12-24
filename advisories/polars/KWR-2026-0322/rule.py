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
        "min_empty", "min_empty", "min_empty",
        "min_prefix", "min_prefix", "min_prefix",
        "max_ext", "max_ext", "max_ext",
        "min_first", "max_first", "no_prefix",
    ])
    op = rng.choice(["==", "<=", "<", ">=", ">"])
    n = rng.choice([100, 150, 200, 200, 300])
    return {
        "n": n,
        "layout": layout,
        "op": op,
        "binary": rng.choice([False, False, True]),
        "page_size": rng.choice([2048, 4096, 4096, 8192, 16384, 1048576]),
        "write_stats": rng.choice([True, True, True, True, True, False]),
        "use_stats": rng.choice([True, True, True, True, False]),
        "pushdown": rng.choice([True, True, True, True, True, False]),
        "count": rng.randint(1, 6),
    }


def applies(p):
    if not (p["write_stats"] and p["use_stats"] and p["pushdown"]):
        return False
    layout = p["layout"]
    op = p["op"]
    if layout in ("min_empty", "min_prefix"):
        if op not in ("==", "<=", "<"):
            return False
    elif layout == "max_ext":
        if op not in ("==", ">=", ">"):
            return False
    else:
        return False
    vals, _ = _build_data(p)
    # Polars checks page size every 128 rows; a second page starts only if
    # bytes accumulated by a 128-row boundary before the trailing target reach page_size.
    target_start = len(vals) - p.get("count", 5 if layout != "max_ext" else 3)
    ps = p["page_size"]
    acc = 0
    for idx, v in enumerate(vals[:target_start], 1):
        acc += len(v) + 4
        if idx % 128 == 0 and acc >= ps:
            return True
    return False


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
