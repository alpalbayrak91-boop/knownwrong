"""scan_parquet is_in drops leading short targets on PLAIN-encoded String/Binary columns."""


def _make_values(p):
    n = p["n"]
    n_long = p.get("n_long", 0)
    n_short = n - n_long
    vals = [f"v{i}" for i in range(n_short)] + [
        f"long_string_value_{i:03d}" for i in range(n_long)
    ]
    if p.get("has_null"):
        vals = [None] + vals
    return vals


def cases():
    return [
        ("129 unique strings, 5 short targets", True,
         {"n": 129, "n_long": 0, "targets": ["v0", "v1", "v2", "v3", "v4"],
          "binary": False, "has_null": False, "pushdown": True}),
        ("130 unique strings, 1 short then 1 long target", True,
         {"n": 130, "n_long": 20, "targets": ["v1", "long_string_value_000"],
          "binary": False, "has_null": False, "pushdown": True}),
        ("130 unique binary values, 5 short targets", True,
         {"n": 130, "n_long": 0, "targets": ["v1", "v2", "v3", "v4", "v5"],
          "binary": True, "has_null": False, "pushdown": True}),
        ("128 unique strings (dictionary-encoded), 5 short targets", False,
         {"n": 128, "n_long": 0, "targets": ["v0", "v1", "v2", "v3", "v4"],
          "binary": False, "has_null": False, "pushdown": True}),
        ("130 unique strings, 4 short targets", False,
         {"n": 130, "n_long": 0, "targets": ["v1", "v2", "v3", "v4"],
          "binary": False, "has_null": False, "pushdown": True}),
        ("130 unique strings, long target first then 5 short", False,
         {"n": 130, "n_long": 20,
          "targets": ["long_string_value_000", "v1", "v2", "v3", "v4", "v5"],
          "binary": False, "has_null": False, "pushdown": True}),
        ("130 unique strings with null, 5 short targets", False,
         {"n": 130, "n_long": 0, "targets": ["v1", "v2", "v3", "v4", "v5"],
          "binary": False, "has_null": True, "pushdown": True}),
        ("130 unique strings, 5 short targets, predicate_pushdown=False", False,
         {"n": 130, "n_long": 0, "targets": ["v1", "v2", "v3", "v4", "v5"],
          "binary": False, "has_null": False, "pushdown": False}),
    ]


def observed(p):
    import os
    import tempfile
    import polars as pl

    vals = _make_values(p)
    targets = list(p["targets"])
    if p["binary"]:
        vals = [v.encode() if v is not None else None for v in vals]
        targets = [t.encode() for t in targets]

    with tempfile.TemporaryDirectory() as d:
        path = os.path.join(d, "data.parquet")
        pl.DataFrame({"id": vals}).write_parquet(path)
        lf = pl.scan_parquet(path).filter(pl.col("id").is_in(targets))
        out = lf.collect(predicate_pushdown=p["pushdown"])
        res = out["id"].to_list()
        if p["binary"]:
            res = [v.decode() if isinstance(v, bytes) else v for v in res]
        return sorted(res)


def expected(p):
    vals = _make_values(p)
    target_set = set(p["targets"])
    return sorted(v for v in vals if v is not None and v in target_set)
