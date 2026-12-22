"""Arrow-backed pandas Series misalign values during repeated-key assignment."""


def cases():
    return [
        ("repeated key before a distinct key", True,
         {"data": [0, 1, 2, 3, 4, 5], "idx": [0, 0, 1], "vals": [-1, -1, -2]}),
        ("three writes to the repeated key", True,
         {"data": [1, 2, 3, 4, 5], "idx": [0, 0, 0, 2], "vals": [10, 10, 10, 40]}),
        ("repeated nonzero key", True,
         {"data": [0, 1, 2, 3, 4], "idx": [1, 1, 3], "vals": [20, 20, 40]}),
        ("unique keys", False,
         {"data": [0, 1, 2, 3, 4, 5], "idx": [0, 1, 2], "vals": [-1, -2, -3]}),
        ("unique keys in reverse order", False,
         {"data": [10, 20, 30, 40], "idx": [3, 1], "vals": [7, 8]}),
        ("single-key list", False,
         {"data": [1, 2, 3, 4, 5], "idx": [2], "vals": [100]}),
    ]


def observed(p):
    import pandas as pd
    import pyarrow as pa

    s = pd.Series(p["data"], dtype=pd.ArrowDtype(pa.int64()))
    s[p["idx"]] = p["vals"]
    return [int(v) for v in s.tolist()]


def expected(p):
    # The issue states "Assignment works like in numpy": apply each key/value
    # pair in order. Every repeated write in cases() uses the same value, so
    # these expected results are also independent of whether duplicate keys
    # are resolved by their first or last occurrence.
    out = list(p["data"])
    for i, v in zip(p["idx"], p["vals"]):
        out[i] = v
    return out
