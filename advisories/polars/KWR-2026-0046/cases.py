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


def _sort_key(v):
    return (v is None, "" if v is None else v)


def same(a, b):
    # Polars top_k/bottom_k do not guarantee output ordering; compare multisets (nulls allowed).
    return sorted(a, key=_sort_key) == sorted(b, key=_sort_key)


def observed(p):
    import polars as pl
    dtype = pl.String if p.get("dtype") == "String" else pl.Categorical
    s = pl.Series("c", p["values"], dtype=dtype)
    return getattr(s, p["which"])(p["k"]).to_list()


def expected(p):
    raw = p["values"]
    k = min(p["k"], len(raw))
    if k <= 0:
        return []
    vals = sorted(v for v in raw if v is not None)
    take = list(reversed(vals[-k:])) if p["which"] == "top_k" else vals[:k]
    # Polars pads with nulls if k exceeds the number of non-null elements.
    if len(take) < k:
        take.extend([None] * (k - len(take)))
    return take
