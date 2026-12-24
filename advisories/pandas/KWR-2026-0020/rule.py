import math
import random


def sample(rng: random.Random):
    dtype = rng.choice(["int64", "int64", "float64", "bool"])
    nrows = rng.randint(1, 3)
    ncols = rng.choice([1, 2, 2, 3])
    form = rng.choice(["dict", "list"])

    if dtype == "bool":
        pool = [False, True]
        data = [[rng.choice(pool) for _ in range(ncols)] for _ in range(nrows)]
        a, b = (False, True) if rng.random() < 0.5 else (True, False)
        c = rng.choice([None, "x", 2])
    elif dtype == "float64":
        pool = [0.0, 1.0, 2.0, 3.0]
        data = [[rng.choice(pool) for _ in range(ncols)] for _ in range(nrows)]
        a, b = rng.sample([0.0, 1.0, 2.0], 2)
        c = rng.choice([None, 9.5, "x", "x"])
    else:
        pool = [0, 1, 2, 3]
        data = [[rng.choice(pool) for _ in range(ncols)] for _ in range(nrows)]
        a, b = rng.sample([0, 1, 2], 2)
        c = rng.choice([None, 1.5, "x", 10])

    if rng.random() < 0.7:
        pairs = [[a, b], [b, c]]
    else:
        pairs = [[b, c], [a, b]]

    return {"data": data, "dtype": dtype, "form": form, "pairs": pairs}


def _can_hold(dtype, val):
    if dtype == "bool":
        return isinstance(val, bool)
    if dtype == "int64":
        return type(val) is int
    if dtype == "float64":
        return val is None or type(val) in (int, float)
    return True


def applies(p):
    data = p["data"]
    if not data or len(data[0]) < 2:
        return False
    (k1, v1), (k2, v2) = p["pairs"]
    if v1 != k2 or k1 == k2:
        return False
    dtype = p["dtype"]
    if not _can_hold(dtype, v1):
        return False
    if _can_hold(dtype, v2):
        return False
    flat = [x for row in data for x in row]
    return (k1 in flat) and (k2 in flat)


def workaround(p):
    import numpy as np
    import pandas as pd

    df = pd.DataFrame(p["data"], dtype=p["dtype"])
    pairs = [(k, np.nan if v is None else v) for k, v in p["pairs"]]
    if p["form"] == "dict":
        mapping = dict(pairs)
        out = df.apply(lambda s: s.replace(mapping))
    else:
        ks = [k for k, _ in pairs]
        vs = [v for _, v in pairs]
        out = df.apply(lambda s: s.replace(ks, vs))

    def norm(v):
        if v is None:
            return None
        if isinstance(v, bool):
            return bool(v)
        if isinstance(v, int):
            return float(v)
        if isinstance(v, float):
            return None if math.isnan(v) else float(v)
        return str(v)

    return [[norm(v) for v in row] for row in out.values.tolist()]
