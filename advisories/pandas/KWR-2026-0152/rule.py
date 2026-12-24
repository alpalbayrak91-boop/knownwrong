import random

CTORS = ("ia", "ia_tuples", "ia_arrays", "ii", "ii_tuples", "ii_arrays")


def sample(rng: random.Random):
    ctor = rng.choice(CTORS)
    closed = rng.choice(["right", "left", "both", "neither"])
    count = rng.randint(1, 3)

    mode = rng.choice([
        "overflow_int64",
        "overflow_uint64",
        "overflow_missing",
        "overflow_neg_right",
        "mixed_int64_uint64",
        "valid_int64",
        "valid_uint64",
        "valid_float",
    ])
    pairs = []
    if mode == "overflow_int64":
        for i in range(count):
            lo = rng.choice([-100, -5, 0, 1, 2 ** 40])
            hi = rng.choice([2 ** 64, 2 ** 64 + 7, 2 ** 70]) if i == count - 1 else lo + rng.randint(1, 50)
            pairs.append([lo, hi])
    elif mode == "overflow_uint64" and ctor in ("ia", "ii"):
        lo = rng.choice([2 ** 63, 2 ** 63 + 10])
        pairs = [[lo, rng.choice([2 ** 64, 2 ** 65])]]
    elif mode == "overflow_missing" and ctor in ("ia", "ii", "ia_tuples", "ii_tuples"):
        pairs = [[rng.choice([-5, 0, 10]), rng.choice([2 ** 64, 2 ** 64 + 1])], None]
        if rng.random() < 0.5:
            pairs.reverse()
    elif mode == "overflow_neg_right":
        pairs = [[-1e20, -(2 ** 63) - rng.choice([1, 5, 100])]]
    elif mode == "mixed_int64_uint64":
        pairs = [[-1, 0], [0, 2 ** 63]]
    elif mode == "valid_uint64" and ctor in ("ia", "ii"):
        lo = rng.choice([2 ** 63, 2 ** 63 + 5])
        pairs = [[lo, rng.choice([lo + 10, 2 ** 64 - 1])]]
    elif mode == "valid_float":
        for _ in range(count):
            lo = float(rng.choice([-10.5, 0.0, 2.5]))
            hi = float(rng.choice([lo + 5.0, float(2 ** 64)]))
            pairs.append([lo, hi])
        if ctor in ("ia", "ii", "ia_tuples", "ii_tuples") and rng.random() < 0.35:
            pairs.append(None)
    else:
        for _ in range(count):
            lo = rng.choice([-(2 ** 63), -50, 0, 5, 2 ** 40])
            hi = rng.choice([lo + 1, lo + 100, 2 ** 63 - 1])
            pairs.append([lo, hi])

    return {"ctor": ctor, "closed": closed, "pairs": pairs}


def applies(p):
    non_null = [x for x in p["pairs"] if x is not None]
    if any(isinstance(x[0], int) and (x[0] < -(2 ** 63) or x[0] >= 2 ** 64) for x in non_null):
        return False
    return any(isinstance(x[1], int) and (x[1] >= 2 ** 64 or x[1] < -(2 ** 63)) for x in non_null)


def workaround(p):
    import pandas as pd

    non_null = [x for x in p["pairs"] if x is not None]
    ints = [v for x in non_null for v in x if isinstance(v, int)]
    if ints:
        fits_int64 = all(-(2 ** 63) <= v <= 2 ** 63 - 1 for v in ints)
        fits_uint64 = p["ctor"] in ("ia", "ii") and all(0 <= v <= 2 ** 64 - 1 for v in ints) and (
            all(v >= 2 ** 63 for v in ints) or all(v <= 2 ** 63 - 1 for v in ints)
        )
        if not (fits_int64 or fits_uint64):
            return {"subtype": "rejected", "left_dtype": "rejected", "right_dtype": "rejected"}

    c = p["ctor"]
    closed = p["closed"]
    pairs = p["pairs"]
    if c in ("ia", "ii"):
        objs = [None if x is None else pd.Interval(x[0], x[1], closed=closed) for x in pairs]
        arr = pd.arrays.IntervalArray(objs) if c == "ia" else pd.IntervalIndex(objs)
    elif c in ("ia_tuples", "ii_tuples"):
        tups = [None if x is None else (x[0], x[1]) for x in pairs]
        cls = pd.arrays.IntervalArray if c == "ia_tuples" else pd.IntervalIndex
        arr = cls.from_tuples(tups, closed=closed)
    else:
        cls = pd.arrays.IntervalArray if c == "ia_arrays" else pd.IntervalIndex
        arr = cls.from_arrays([x[0] for x in pairs], [x[1] for x in pairs], closed=closed)

    return {
        "subtype": str(arr.dtype.subtype),
        "left_dtype": str(arr.left.dtype),
        "right_dtype": str(arr.right.dtype),
    }
