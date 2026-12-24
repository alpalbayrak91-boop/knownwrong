"""Misordered multi-page Parquet string/binary statistics prune matching row groups."""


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
    else:  # no_prefix
        vals = [f"b{i:04d}:" + "x" * 58 for i in range(120)] + [
            f"a{i:04d}:" + "x" * 58 for i in range(120)
        ]
        target = vals[-1]
    return vals, target


def cases():
    return [
        ("empty string in later page, String, ==", True,
         {"layout": "min_empty", "op": "==", "binary": False, "page_size": 4096,
          "write_stats": True, "use_stats": True, "pushdown": True, "count": 5}),
        ("non-empty prefix 'ab' in later page, String, ==", True,
         {"layout": "min_prefix", "op": "==", "binary": False, "page_size": 4096,
          "write_stats": True, "use_stats": True, "pushdown": True, "count": 5}),
        ("extended max string in later page, String, >=", True,
         {"layout": "max_ext", "op": ">=", "binary": False, "page_size": 4096,
          "write_stats": True, "use_stats": True, "pushdown": True, "count": 3}),
        ("empty bytes in later page, Binary, ==", True,
         {"layout": "min_empty", "op": "==", "binary": True, "page_size": 4096,
          "write_stats": True, "use_stats": True, "pushdown": True, "count": 5}),
        ("same empty-string layout in single data page", False,
         {"layout": "min_empty", "op": "==", "binary": False, "page_size": 1048576,
          "write_stats": True, "use_stats": True, "pushdown": True, "count": 5}),
        ("same multi-page file with use_statistics=False", False,
         {"layout": "min_empty", "op": "==", "binary": False, "page_size": 4096,
          "write_stats": True, "use_stats": False, "pushdown": True, "count": 5}),
        ("empty string in first page", False,
         {"layout": "min_first", "op": "==", "binary": False, "page_size": 4096,
          "write_stats": True, "use_stats": True, "pushdown": True, "count": 5}),
        ("multiple pages with no prefix-related min/max", False,
         {"layout": "no_prefix", "op": "==", "binary": False, "page_size": 4096,
          "write_stats": True, "use_stats": True, "pushdown": True, "count": 5}),
    ]


def observed(p):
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
        lf = pl.scan_parquet(path, use_statistics=p["use_stats"])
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
            # Strictly between 'z0199' and 'z0199_ext'
            bound = b"z0199" if p["binary"] else "z0199"
            lf = lf.filter(pl.col("s") > bound)
        out = lf.collect(predicate_pushdown=p["pushdown"])
        return int(out.height)


def expected(p):
    vals, target = _build_data(p)
    op = p["op"]
    if op == "==":
        return sum(1 for v in vals if v == target)
    if op == "<=":
        return sum(1 for v in vals if v <= target)
    if op == ">=":
        return sum(1 for v in vals if v >= target)
    if op == "<":
        return sum(1 for v in vals if v < target + "0")
    if op == ">":
        return sum(1 for v in vals if v > "z0199")
    raise ValueError(op)
