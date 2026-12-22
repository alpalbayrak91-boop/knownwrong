"""pandas.DataFrame() iterates the keys of a non-dict Mapping instead of using its items."""


def cases():
    return [
        ("mappingproxy, two list columns", True,
         {"kind": "proxy", "items": [("a", [1, 2]), ("b", [3, 4])]}),
        ("mappingproxy, three list columns", True,
         {"kind": "proxy", "items": [("x", [10, 20, 30]), ("y", [1, 2, 3])]}),
        ("mappingproxy, single column", True,
         {"kind": "proxy", "items": [("only", [5, 6])]}),
        ("plain dict, two list columns", False,
         {"kind": "dict", "items": [("a", [1, 2]), ("b", [3, 4])]}),
        ("plain dict, three list columns", False,
         {"kind": "dict", "items": [("x", [10, 20, 30]), ("y", [1, 2, 3])]}),
        ("plain dict, single column", False,
         {"kind": "dict", "items": [("only", [5, 6])]}),
    ]


def _mapping(p):
    import types
    d = dict(p["items"])
    if p["kind"] == "proxy":
        return types.MappingProxyType(d)
    return d


def observed(p):
    import pandas as pd
    df = pd.DataFrame(_mapping(p))
    # Report the frame as plain data: column labels and each column's values as strings,
    # so a frame built from the keys (labels 0, values 'a', 'b') is distinguishable.
    return {"columns": [str(c) for c in df.columns],
            "data": [[str(v) for v in df[c].tolist()] for c in df.columns]}


def expected(p):
    # A Mapping passed to DataFrame is column data: the keys become the column labels
    # and each value becomes that column's entries (same as DataFrame(dict(m))).
    # So the frame has one column per key, in insertion order, holding the values.
    return {"columns": [k for k, _ in p["items"]],
            "data": [[str(v) for v in vals] for _, vals in p["items"]]}
