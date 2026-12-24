import math
import random


def sample(rng: random.Random):
    dtype = rng.choice(["int64", "int64", "int32", "int8", "uint8", "float64", "float32", "bool"])
    nrows = rng.randint(1, 3)
    ncols = rng.choice([1, 2, 2, 3])
    form = rng.choice(["dict", "list"])

    if dtype == "bool":
        pool = [False, True]
        data = [[rng.choice(pool) for _ in range(ncols)] for _ in range(nrows)]
        a, b = (False, True) if rng.random() < 0.5 else (True, False)
        c = rng.choice([None, "x", 2])
        pairs = [[a, b], [b, c]] if rng.random() < 0.7 else [[b, c], [a, b]]
    elif dtype.startswith("float"):
        pool = [0.0, 1.0, 2.0, 3.0]
        data = [[rng.choice(pool) for _ in range(ncols)] for _ in range(nrows)]
        a, b, d = rng.sample([0.0, 1.0, 2.0, 3.0], 3)
        c = rng.choice([None, 9.5, "x", "x"])
        if rng.random() < 0.2:
            pairs = [[a, b], [b, c], [d, 5.0]]
        elif rng.random() < 0.7:
            pairs = [[a, b], [b, c]]
        else:
            pairs = [[b, c], [a, b]]
    else:
        pool = [0, 1, 2, 3]
        data = [[rng.choice(pool) for _ in range(ncols)] for _ in range(nrows)]
        a, b, d = rng.sample([0, 1, 2, 3], 3)
        c = rng.choice([None, 1.5, "x", 10])
        if rng.random() < 0.2:
            pairs = [[a, b], [b, c], [d, 9]]
        elif rng.random() < 0.7:
            pairs = [[a, b], [b, c]]
        else:
            pairs = [[b, c], [a, b]]

    return {"data": data, "dtype": dtype, "form": form, "pairs": pairs}


def _can_hold(dtype, val):
    if dtype == "bool":
        return isinstance(val, bool)
    if dtype.startswith(("int", "uint")):
        return type(val) is int
    if dtype.startswith("float"):
        return val is None or type(val) in (int, float)
    return True


def _upcast_dtype(dtype, val):
    if _can_hold(dtype, val):
        return dtype
    if isinstance(val, str):
        return "object"
    if val is None or isinstance(val, float):
        return "float64"
    if isinstance(val, int) and dtype == "bool":
        return "object"
    return "object"


def applies(p):
    data = p["data"]
    if not data or len(data[0]) < 2:
        return False
    pairs = p["pairs"]
    if len(pairs) < 2:
        return False
    orig_flat = [x for row in data for x in row]
    cur_vals = list(orig_flat)
    cur_dtype = p["dtype"]
    produced = [False] * len(cur_vals)
    for k, v in pairs:
        if k == v:
            continue
        orig_has_k = any((x == k and not prod) for x, prod in zip(cur_vals, produced))
        if not _can_hold(cur_dtype, v):
            if orig_has_k and any((x == k and prod) for x, prod in zip(cur_vals, produced)):
                return True
            if orig_has_k:
                cur_dtype = _upcast_dtype(cur_dtype, v)
                for idx in range(len(cur_vals)):
                    if cur_vals[idx] == k and not produced[idx]:
                        cur_vals[idx] = v
                        produced[idx] = True
        else:
            for idx in range(len(cur_vals)):
                if cur_vals[idx] == k and not produced[idx]:
                    cur_vals[idx] = v
                    produced[idx] = True
    return False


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
