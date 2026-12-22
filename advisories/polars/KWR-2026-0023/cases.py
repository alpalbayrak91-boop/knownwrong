"""polars streaming group_by on a literal with pl.len() returns 1 instead of the row count."""


def cases():
    return [
        ("3 rows, literal key, streaming", True, {"n": 3, "engine": "streaming"}),
        ("5 rows, literal key, streaming", True, {"n": 5, "engine": "streaming"}),
        ("2 rows, literal key, streaming", True, {"n": 2, "engine": "streaming"}),
        ("3 rows, literal key, in-memory", False, {"n": 3, "engine": "in-memory"}),
        ("5 rows, literal key, in-memory", False, {"n": 5, "engine": "in-memory"}),
        ("3 rows, column key, streaming", False, {"n": 3, "engine": "streaming", "key": "col"}),
    ]


def observed(p):
    import polars as pl

    n = p["n"]
    lf = pl.LazyFrame({"a": [str(i) for i in range(n)]})
    if p.get("key") == "col":
        # group by a real column: every row is its own group, len is 1 per group
        out = lf.group_by("a").agg(pl.len()).collect(engine=p["engine"])
        return sorted(int(v) for v in out["len"].to_list())
    out = lf.group_by(pl.lit("G")).agg(pl.len()).collect(engine=p["engine"])
    return [int(v) for v in out["len"].to_list()]


def expected(p):
    # Grouping by a constant puts every input row in one group, so the length
    # aggregate of that group is the number of rows in the frame.
    n = p["n"]
    if p.get("key") == "col":
        # Each distinct value of "a" is its own group of size 1.
        return [1] * n
    return [n]
