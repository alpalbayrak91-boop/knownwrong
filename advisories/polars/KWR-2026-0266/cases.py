"""A lazy filter is pushed past unnest when the struct and unnested field share a name."""


def cases():
    return [
        ("name collision, integer values", True,
         {"values": [1, 1, 2, 3], "struct": "a", "target": 1}),
        ("name collision, repeated target", True,
         {"values": [5, 5, 5, 7, 7], "struct": "a", "target": 7}),
        ("name collision, string values", True,
         {"values": ["x", "x", "y"], "struct": "a", "target": "y"}),
        ("distinct struct name, integer values", False,
         {"values": [1, 1, 2, 3], "struct": "stats", "target": 1}),
        ("distinct struct name, repeated target", False,
         {"values": [5, 5, 5, 7, 7], "struct": "stats", "target": 7}),
        ("distinct struct name, string values", False,
         {"values": ["x", "x", "y"], "struct": "stats", "target": "y"}),
    ]


def observed(p):
    import polars as pl

    counts = pl.col("a").value_counts()
    if p["struct"] != "a":
        counts = counts.alias(p["struct"])
    lf = (
        pl.LazyFrame({"a": p["values"]})
        .select(counts)
        .unnest(p["struct"])
    )
    out = lf.filter(pl.col("a") == p["target"]).collect()
    return sorted(int(c) for c in out["count"].to_list())


def expected(p):
    # value_counts() returns one row per distinct value, containing that value's
    # multiplicity. Filtering its unnested value field to target therefore keeps
    # exactly one row when target occurs, whose count is computed directly here.
    n = sum(1 for value in p["values"] if value == p["target"])
    return [n] if n > 0 else []
