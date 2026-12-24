"""MultiIndex.get_indexer can return a missing-value entry's position instead of -1 for an absent tuple."""


def cases():
    nan = float("nan")
    return [
        ("nan in index, query value absent", True,
         {"index": [("A", nan), ("A", 2.0)], "query": [("A", 1.0), ("A", 2.0)]}),
        ("nan in index, query value absent, single query", True,
         {"index": [("A", nan), ("A", 2.0)], "query": [("A", 3.0)]}),
        ("nan in index, query value absent, nan not first", True,
         {"index": [("A", 2.0), ("A", nan)], "query": [("A", 1.0), ("A", 2.0)]}),
        ("None in object level, query value absent", True,
         {"index": [("A", None), ("A", "b")], "query": [("A", "x"), ("A", "b")]}),
        ("nan in both levels, both query values absent", True,
         {"index": [(nan, nan), (2.0, 2.0)], "query": [(1.0, 1.0)]}),
        ("nan in both, exact match", False,
         {"index": [("A", nan), ("A", 2.0)], "query": [("A", nan), ("A", 2.0)]}),
        ("no nan anywhere, absent tuple", False,
         {"index": [("A", 1.0), ("A", 2.0)], "query": [("A", 3.0), ("A", 2.0)]}),
        ("nan in index, query value present elsewhere in level", False,
         {"index": [("A", nan), ("B", 1.0)], "query": [("A", 1.0), ("B", 1.0)]}),
        ("other level does not match nan entry", False,
         {"index": [("A", nan), ("B", 2.0)], "query": [("B", 1.0)]}),
    ]


def _is_missing(x):
    return x is None or (isinstance(x, float) and x != x)


def _same(a, b):
    if _is_missing(a) and _is_missing(b):
        return True
    if _is_missing(a) or _is_missing(b):
        return False
    return a == b


def observed(p):
    import pandas as pd

    index = pd.MultiIndex.from_tuples(p["index"])
    query = pd.MultiIndex.from_tuples(p["query"])
    return [int(v) for v in index.get_indexer(query)]


def expected(p):
    # get_indexer returns, for each key in the query, the position of the identical
    # tuple in the index, or -1 when the tuple is not present. Missing values in a
    # level match missing values in the same level.
    out = []
    for key in p["query"]:
        pos = -1
        for i, entry in enumerate(p["index"]):
            if len(entry) == len(key) and all(_same(a, b) for a, b in zip(entry, key)):
                pos = i
                break
        out.append(pos)
    return out
