"""pandas IntervalArray and IntervalIndex derive their subtype from left only, accepting out-of-range right endpoints."""


def cases():
    return [
        ("IntervalArray, int64 left, right >= 2**64", True,
         {"ctor": "ia", "closed": "right", "pairs": [[0, 2 ** 64]]}),
        ("IntervalIndex.from_tuples, multiple intervals", True,
         {"ctor": "ii_tuples", "closed": "left", "pairs": [[0, 10], [10, 2 ** 64 + 5]]}),
        ("IntervalArray, uint64 left, right >= 2**64", True,
         {"ctor": "ia", "closed": "both", "pairs": [[2 ** 63, 2 ** 64]]}),
        ("IntervalIndex, missing value + right >= 2**64", True,
         {"ctor": "ii", "closed": "right", "pairs": [[0, 2 ** 64], None]}),
        ("IntervalArray.from_arrays, int64 left, right >= 2**64", True,
         {"ctor": "ia_arrays", "closed": "neither", "pairs": [[-5, 2 ** 64]]}),
        ("IntervalArray, float64 left, right < -2**63", True,
         {"ctor": "ia", "closed": "right", "pairs": [[-1e20, -(2 ** 63) - 1]]}),
        ("both endpoints fit in int64", False,
         {"ctor": "ia", "closed": "right", "pairs": [[-(2 ** 63), 2 ** 63 - 1]]}),
        ("both endpoints fit in uint64", False,
         {"ctor": "ii", "closed": "right", "pairs": [[2 ** 63, 2 ** 64 - 1]]}),
        ("float64 endpoints up to 2**64", False,
         {"ctor": "ii_tuples", "closed": "left", "pairs": [[0.0, float(2 ** 64)]]}),
        ("from_arrays within int64", False,
         {"ctor": "ii_arrays", "closed": "both", "pairs": [[1, 10], [10, 100]]}),
    ]


def _build(p):
    import pandas as pd

    c = p["ctor"]
    closed = p["closed"]
    pairs = p["pairs"]
    if c in ("ia", "ii"):
        objs = [None if x is None else pd.Interval(x[0], x[1], closed=closed) for x in pairs]
        return pd.arrays.IntervalArray(objs) if c == "ia" else pd.IntervalIndex(objs)
    if c in ("ia_tuples", "ii_tuples"):
        tups = [None if x is None else (x[0], x[1]) for x in pairs]
        cls = pd.arrays.IntervalArray if c == "ia_tuples" else pd.IntervalIndex
        return cls.from_tuples(tups, closed=closed)
    lefts = [x[0] for x in pairs]
    rights = [x[1] for x in pairs]
    cls = pd.arrays.IntervalArray if c == "ia_arrays" else pd.IntervalIndex
    return cls.from_arrays(lefts, rights, closed=closed)


def observed(p):
    arr = _build(p)
    return {
        "subtype": str(arr.dtype.subtype),
        "left_dtype": str(arr.left.dtype),
        "right_dtype": str(arr.right.dtype),
    }


def expected(p):
    # IntervalArray/IntervalIndex requires both endpoints to share one supported
    # numeric subtype; an integer endpoint outside int64/uint64 overflows into object and must be rejected.
    non_null = [x for x in p["pairs"] if x is not None]
    has_none = any(x is None for x in p["pairs"])
    has_float = any(isinstance(x[0], float) or isinstance(x[1], float) for x in non_null)
    if any(
        (isinstance(x[0], int) and (x[0] < -(2 ** 63) or x[0] >= 2 ** 64))
        or (isinstance(x[1], int) and (x[1] < -(2 ** 63) or x[1] >= 2 ** 64))
        for x in non_null
    ):
        return {"subtype": "rejected", "left_dtype": "rejected", "right_dtype": "rejected"}
    ints = [v for x in non_null for v in x if isinstance(v, int)]
    has_neg = any(v < 0 for v in ints)
    has_u64 = any(v >= 2 ** 63 for v in ints)
    if has_float or has_none or (has_neg and has_u64):
        dt = "float64"
    elif has_u64:
        dt = "uint64"
    else:
        dt = "int64"
    return {"subtype": dt, "left_dtype": dt, "right_dtype": dt}
