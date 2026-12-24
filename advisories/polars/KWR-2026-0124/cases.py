"""polars CSE merges distinct is_in filters with >=1000-element literals on a shared LazyFrame."""


def cases():
    return [
        ("disjoint 1000-element lists, concat", True,
         {"rows": ["a", "b", "c"], "hit_a": ["a"], "hit_b": ["b"], "len_a": 1000, "len_b": 1000, "cse": True, "same_src": True}),
        ("different lengths 1000 vs 1005, concat", True,
         {"rows": ["a", "b", "c"], "hit_a": ["a"], "hit_b": ["b"], "len_a": 1000, "len_b": 1005, "cse": True, "same_src": True}),
        ("1001-element lists, reversed order", True,
         {"rows": ["a", "b", "c"], "hit_a": ["b"], "hit_b": ["a"], "len_a": 1001, "len_b": 1001, "cse": True, "same_src": True}),
        ("999-element lists (below threshold)", False,
         {"rows": ["a", "b", "c"], "hit_a": ["a"], "hit_b": ["b"], "len_a": 999, "len_b": 999, "cse": True, "same_src": True}),
        ("999 vs 1000 mixed threshold", False,
         {"rows": ["a", "b", "c"], "hit_a": ["a"], "hit_b": ["b"], "len_a": 999, "len_b": 1000, "cse": True, "same_src": True}),
        ("1000-element lists, cse disabled", False,
         {"rows": ["a", "b", "c"], "hit_a": ["a"], "hit_b": ["b"], "len_a": 1000, "len_b": 1000, "cse": False, "same_src": True}),
        ("1000-element lists, distinct sources", False,
         {"rows": ["a", "b", "c"], "hit_a": ["a"], "hit_b": ["b"], "len_a": 1000, "len_b": 1000, "cse": True, "same_src": False}),
    ]


def _make_list(hits, total_len, prefix):
    pad_n = max(0, total_len - len(hits))
    return list(hits) + [f"{prefix}_{i}" for i in range(pad_n)]


def observed(p):
    import polars as pl

    a = _make_list(p["hit_a"], p["len_a"], "pa")
    b = _make_list(p["hit_b"], p["len_b"], "pb")
    s1 = pl.LazyFrame({"x": pl.Series("x", p["rows"], dtype=pl.String)})
    s2 = s1 if p["same_src"] else pl.LazyFrame({"x": pl.Series("x", p["rows"], dtype=pl.String)})
    lf1 = s1.filter(pl.col("x").is_in(a))
    lf2 = s2.filter(pl.col("x").is_in(b))
    opts = pl.QueryOptFlags(comm_subplan_elim=p["cse"])
    return pl.concat([lf1, lf2]).collect(optimizations=opts)["x"].to_list()


def expected(p):
    rows = p["rows"]
    sa, sb = set(p["hit_a"]), set(p["hit_b"])
    return [x for x in rows if x in sa] + [x for x in rows if x in sb]
