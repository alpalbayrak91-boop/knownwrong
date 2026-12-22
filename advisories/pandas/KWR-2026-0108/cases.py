"""MultiIndex.get_indexer can return a NaN-containing entry's position instead of -1 for an absent tuple."""


def cases():
    return [
        ("nan in index, query value absent", True,
         {"index": [("A", float("nan")), ("A", 2.0)], "query": [("A", 1.0), ("A", 2.0)]}),
        ("nan in index, query value absent, single query", True,
         {"index": [("A", float("nan")), ("A", 2.0)], "query": [("A", 3.0)]}),
        ("nan in index, query value absent, nan not first", True,
         {"index": [("A", 2.0), ("A", float("nan"))], "query": [("A", 1.0), ("A", 2.0)]}),
        ("nan in both, exact match", False,
         {"index": [("A", float("nan")), ("A", 2.0)], "query": [("A", float("nan")), ("A", 2.0)]}),
        ("no nan anywhere, absent tuple", False,
         {"index": [("A", 1.0), ("A", 2.0)], "query": [("A", 3.0), ("A", 2.0)]}),
        ("nan in both, exact match on second level", False,
         {"index": [("A", float("nan")), ("B", 2.0)], "query": [("A", float("nan")), ("B", 2.0)]}),
        ("nan in index, query value present elsewhere in level", False,
         {"index": [("A", float("nan")), ("A", 2.0)], "query": [("A", 2.0), ("A", float("nan"))]}),
    ]


def _same(a, b):
    # NaN equals NaN for the purpose of tuple identity in an index.
    if isinstance(a, float) and isinstance(b, float) and a != a and b != b:
        return True
    return a == b


def observed(p):
    import pandas as pd
    index = pd.MultiIndex.from_tuples(p["index"])
    query = pd.MultiIndex.from_tuples(p["query"])
    return [int(v) for v in index.get_indexer(query)]


def expected(p):
    # get_indexer returns, for each key in the query, the position of the identical
    # tuple in the index, or -1 when the tuple is not present. NaN in a level is
    # treated as a value that matches NaN in the same level (as in Index.get_indexer).
    out = []
    for key in p["query"]:
        pos = -1
        for i, entry in enumerate(p["index"]):
            if len(entry) == len(key) and all(_same(a, b) for a, b in zip(entry, key)):
                pos = i
                break
        out.append(pos)
    return out
