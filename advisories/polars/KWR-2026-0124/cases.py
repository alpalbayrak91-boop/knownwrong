"""polars: lazy pl.concat of two large distinct is_in filters on one source duplicates the second branch."""


def cases():
    # Equal-length lists differing only in the first element, sharing identical padding.
    # 1001 and 1002 elements are the sizes that actually trigger the bug.
    pad1000 = ["pad_%d" % i for i in range(1000)]
    pad1001 = ["pad_%d" % i for i in range(1001)]
    big_a = ["a"] + pad1000          # 1001 elements
    big_b = ["b"] + pad1000          # 1001 elements
    big_a2 = ["a"] + pad1001         # 1002 elements
    big_b2 = ["b"] + pad1001         # 1002 elements
    small_a = ["a", "pad_0"]
    small_b = ["b", "pad_0"]
    return [
        ("1001-element lists, concat a+b", True, {"a": big_a, "b": big_b}),
        ("1001-element lists, concat b+a", True, {"a": big_b, "b": big_a}),
        ("1002-element lists, concat a+b", True, {"a": big_a2, "b": big_b2}),
        ("1002-element lists, concat b+a", True, {"a": big_b2, "b": big_a2}),
        ("small lists, concat a+b", False, {"a": small_a, "b": small_b}),
        ("small lists, concat b+a", False, {"a": small_b, "b": small_a}),
        ("large lists, single branch only", False, {"a": big_a, "b": None}),
        ("large lists, identical filters", False, {"a": big_a, "b": big_a}),
    ]


def observed(p):
    import polars as pl

    df = pl.DataFrame({"x": ["a", "b", "c"], "v": [1, 2, 3]})
    lf = df.lazy()
    lf1 = lf.filter(pl.col("x").is_in(p["a"]))
    if p["b"] is None:
        out = lf1.collect()
    else:
        lf2 = lf.filter(pl.col("x").is_in(p["b"]))
        out = pl.concat([lf1, lf2]).collect()
    return out["x"].to_list()


def expected(p):
    # A union of two filters over the same frame is the concatenation of the rows
    # selected by each filter, in branch order (pl.concat stacks frames vertically).
    rows = ["a", "b", "c"]
    first = [x for x in rows if x in p["a"]]
    if p["b"] is None:
        return first
    second = [x for x in rows if x in p["b"]]
    return first + second
