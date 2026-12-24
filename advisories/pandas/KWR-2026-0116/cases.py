"""pandas factorize() on a chunked Arrow dictionary array drops categories from later chunks."""


def cases():
    return [
        ("concat of two dictionary series", True,
         {"chunks": [["a"], ["b"]]}),
        ("three chunks, distinct dictionaries", True,
         {"chunks": [["x"], ["y"], ["z"]]}),
        ("second chunk repeats and adds a value", True,
         {"chunks": [["a", "b"], ["b", "c"]]}),
        ("two chunks with sort=True", True,
         {"chunks": [["b"], ["a"]], "sort": True}),
        ("pd.factorize on two chunks", True,
         {"chunks": [["a"], ["b"]], "api": "pd"}),
        ("Index.factorize on two chunks", True,
         {"chunks": [["a"], ["b"]], "api": "index"}),
        ("single chunk, no concat", False,
         {"chunks": [["a", "b"]]}),
        ("concat of two chunks with identical dictionaries", False,
         {"chunks": [["a", "b"], ["a", "b"]]}),
        ("concat of two chunks, second is a subset of the first", False,
         {"chunks": [["a", "b"], ["a"]]}),
        ("empty first chunk, single value in second", False,
         {"chunks": [[], ["b"]]}),
    ]


def _make_series(p):
    import pandas as pd
    import pyarrow as pa

    vtype_name = p.get("val_type", "string")
    vtype = {"string": pa.string(), "int64": pa.int64(), "float64": pa.float64()}[vtype_name]
    dt = pd.ArrowDtype(pa.dictionary(pa.int32(), vtype))
    parts = [pd.Series(c, dtype=dt) for c in p["chunks"]]
    return parts[0] if len(parts) == 1 else pd.concat(parts, ignore_index=True)


def observed(p):
    import pandas as pd

    s = _make_series(p)
    api = p.get("api", "series")
    sort = p.get("sort", False)
    if api == "pd":
        codes, uniques = pd.factorize(s, sort=sort)
    elif api == "index":
        codes, uniques = pd.Index(s).factorize(sort=sort)
    else:
        codes, uniques = s.factorize(sort=sort)
    return {
        "codes": [int(c) for c in codes],
        "uniques": [None if pd.isna(u) else str(u) for u in uniques],
    }


def expected(p):
    flat = [v for chunk in p["chunks"] for v in chunk]
    uniques = []
    for v in flat:
        if v is None:
            continue
        if v not in uniques:
            uniques.append(v)
    if p.get("sort", False):
        uniques = sorted(uniques)
    codes = [-1 if v is None else uniques.index(v) for v in flat]
    return {"codes": codes, "uniques": [str(u) for u in uniques]}
