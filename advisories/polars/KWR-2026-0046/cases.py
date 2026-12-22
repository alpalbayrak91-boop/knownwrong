"""polars Series.top_k / bottom_k rank Categorical values by physical code instead of lexically."""


def cases():
    return [
        ("top_k, report example", True,
         {"values": ["9", "1", "5", "3"], "k": 2, "which": "top_k"}),
        ("bottom_k, report example", True,
         {"values": ["9", "1", "5", "3"], "k": 2, "which": "bottom_k"}),
        ("top_k, words", True,
         {"values": ["pear", "apple", "fig", "banana"], "k": 2, "which": "top_k"}),
        ("bottom_k, words", True,
         {"values": ["pear", "apple", "fig", "banana"], "k": 2, "which": "bottom_k"}),
        ("top_k, same elements but different order", True,
         {"values": ["b", "a", "d", "c"], "k": 2, "which": "top_k"}),
        ("bottom_k, same elements but different order", True,
         {"values": ["b", "a", "d", "c"], "k": 2, "which": "bottom_k"}),
        ("top_k, k=1 agrees despite non-lexical codes", False,
         {"values": ["b", "a", "c"], "k": 1, "which": "top_k"}),
        ("bottom_k, k=1 agrees despite non-lexical codes", False,
         {"values": ["a", "c", "b"], "k": 1, "which": "bottom_k"}),
        ("top_k, first appearance already lexical", False,
         {"values": ["1", "3", "5", "9"], "k": 2, "which": "top_k"}),
        ("bottom_k, first appearance already lexical", False,
         {"values": ["1", "3", "5", "9"], "k": 2, "which": "bottom_k"}),
        ("top_k, String dtype", False,
         {"values": ["9", "1", "5", "3"], "k": 2, "which": "top_k", "dtype": "String"}),
        ("bottom_k, String dtype", False,
         {"values": ["9", "1", "5", "3"], "k": 2, "which": "bottom_k", "dtype": "String"}),
    ]


def observed(p):
    import polars as pl
    dtype = pl.String if p.get("dtype") == "String" else pl.Categorical
    s = pl.Series("c", p["values"], dtype=dtype)
    return getattr(s, p["which"])(p["k"]).to_list()


def expected(p):
    # Documented rule: Categorical values are ordered lexically, as in Series.sort().
    # Thus top_k(k) returns the k largest strings in descending order, while
    # bottom_k(k) returns the k smallest strings in ascending order.
    vals = sorted(p["values"])
    k = p["k"]
    if p["which"] == "top_k":
        return list(reversed(vals[-k:]))
    return vals[:k]
