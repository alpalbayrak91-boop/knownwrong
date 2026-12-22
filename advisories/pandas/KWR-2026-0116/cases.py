"""pandas Series.factorize() on a chunked Arrow dictionary array drops categories from later chunks."""


def cases():
    return [
        ("concat of two dictionary series", True,
         {"chunks": [["a"], ["b"]]}),
        ("three chunks, distinct dictionaries", True,
         {"chunks": [["x"], ["y"], ["z"]]}),
        ("second chunk repeats and adds a value", True,
         {"chunks": [["a", "b"], ["b", "c"]]}),
        ("single chunk, no concat", False,
         {"chunks": [["a", "b"]]}),
        ("concat of two chunks with identical dictionaries", False,
         {"chunks": [["a", "b"], ["a", "b"]]}),
        ("concat of two chunks, second is a subset of the first", False,
         {"chunks": [["a", "b"], ["a"]]}),
    ]


def observed(p):
    import pandas as pd
    import pyarrow as pa

    def _dict_series(values):
        return pd.Series(values, dtype=pd.ArrowDtype(pa.dictionary(pa.int32(), pa.string())))

    s = pd.concat([_dict_series(c) for c in p["chunks"]], ignore_index=True)
    codes, uniques = s.factorize()
    return {"codes": [int(c) for c in codes], "uniques": [str(u) for u in uniques]}


def expected(p):
    # factorize() assigns codes 0, 1, 2, ... in order of first appearance and returns the
    # corresponding unique values; the uniques must cover every value present in the Series.
    flat = [v for chunk in p["chunks"] for v in chunk]
    uniques = []
    codes = []
    for v in flat:
        if v not in uniques:
            uniques.append(v)
        codes.append(uniques.index(v))
    return {"codes": codes, "uniques": uniques}
