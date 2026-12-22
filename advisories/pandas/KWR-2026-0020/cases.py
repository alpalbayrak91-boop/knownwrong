"""pandas.DataFrame.replace with a dict {a: b, b: nan} replaces b twice."""


def cases():
    return [
        ("issue example", True, {"data": [[0, 1], [1, 0], [2, 2]], "mapping": [[0, 1], [1, None]]}),
        ("two columns, chain 3->4", True, {"data": [[3, 4], [4, 3]], "mapping": [[3, 4], [4, None]]}),
        ("two columns, chain 5->6", True, {"data": [[5, 6], [6, 5], [7, 7]], "mapping": [[5, 6], [6, None]]}),
        ("no nan target", False, {"data": [[0, 1], [1, 0], [2, 2]], "mapping": [[0, 1], [1, 10]]}),
        ("nan target not produced", False, {"data": [[0, 1], [1, 0], [2, 2]], "mapping": [[0, 7], [1, None]]}),
        ("disjoint keys", False, {"data": [[0, 1], [2, 3]], "mapping": [[0, 9], [1, None]]}),
    ]


def observed(p):
    import pandas as pd
    df = pd.DataFrame(p["data"])
    mapping = {k: v for k, v in p["mapping"]}
    return df.replace(mapping).values.tolist()


def expected(p):
    # DataFrame.replace applies the mapping to the original values only: each cell is
    # looked up once in the dict, and a replacement value is never itself replaced.
    # (pandas 1.3 behaviour, restored in 1.4.2.)
    mapping = {k: v for k, v in p["mapping"]}
    out = []
    for row in p["data"]:
        out.append([mapping.get(v, v) for v in row])
    return out
