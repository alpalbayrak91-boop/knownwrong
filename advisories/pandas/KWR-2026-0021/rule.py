import random


EA_DTYPES = [
    "string",
    "Int8",
    "Int16",
    "Int32",
    "Int64",
    "UInt8",
    "UInt16",
    "UInt32",
    "UInt64",
    "Float32",
    "Float64",
    "boolean",
]
NON_EA_DTYPES = ["object", "int64", "float64"]


def _vals_for(dtype):
    if dtype in ("string", "object"):
        return ["a1", "a2", "a3"], ["b1", "b2", "b3", "b4"], ["c1", "c2", "c3", "c4"]
    if dtype in ("Float32", "Float64", "float64"):
        return [1.0, 2.0, 3.0], [10.0, 20.0, 30.0, 40.0], [50.0, 60.0, 70.0]
    if dtype == "boolean":
        return [False, True], [False, True, False, True], [False, True, False]
    return [1, 2, 3], [10, 20, 30, 40], [50, 60, 70]


def sample(rng: random.Random):
    fn = rng.choice(["df.join", "mi.join", "idx.join", "merge"])
    dtype = rng.choice(EA_DTYPES + NON_EA_DTYPES)
    how = rng.choice(["inner", "inner", "left", "right", "outer"])
    keys, b_pool, c_pool = _vals_for(dtype)
    n_l = rng.randint(1, 4)
    n_r = rng.randint(1, 4)
    l_keys = [rng.choice(keys[:2] if rng.random() < 0.7 else keys) for _ in range(n_l)]
    r_keys = [rng.choice(keys[:2] if rng.random() < 0.7 else keys) for _ in range(n_r)]
    if rng.random() < 0.85:
        l_keys.sort()
    if rng.random() < 0.85:
        r_keys.sort()
    if fn == "idx.join":
        return {"fn": fn, "how": how, "dtype": dtype, "left": l_keys, "right": r_keys}
    left = [[k, b_pool[i % len(b_pool)]] for i, k in enumerate(l_keys)]
    right = [[k, c_pool[i % len(c_pool)]] for i, k in enumerate(r_keys)]
    return {"fn": fn, "how": how, "dtype": dtype, "left": left, "right": right}


def _is_mono_inc(seq):
    return all(a <= b for a, b in zip(seq, seq[1:]))


def applies(p):
    if p["dtype"] not in EA_DTYPES:
        return False
    how = p["how"]
    if how == "outer":
        return False
    if p["fn"] == "idx.join":
        lk, rk = p["left"], p["right"]
    else:
        lk = [r[0] for r in p["left"]]
        rk = [r[0] for r in p["right"]]
    if not lk or not rk:
        return False
    if not (_is_mono_inc(lk) and _is_mono_inc(rk)):
        return False
    l_unique = len(set(lk)) == len(lk)
    r_unique = len(set(rk)) == len(rk)
    if l_unique == r_unique:
        return False
    common = set(lk) & set(rk)
    if not common:
        return False
    if l_unique and not r_unique:
        return how in ("inner", "left") and any(rk.count(k) > 1 for k in common)
    return how in ("inner", "right") and any(lk.count(k) > 1 for k in common)


def workaround(p):
    import pandas as pd

    fn = p["fn"]
    how = p["how"]
    if fn == "idx.join":
        x = pd.Index(p["left"], dtype=object)
        y = pd.Index(p["right"], dtype=object)
        return len(x.join(y, how=how))
    if fn == "mi.join":
        x = pd.MultiIndex.from_arrays(
            [pd.Series([r[0] for r in p["left"]], dtype=object),
             pd.Series([r[1] for r in p["left"]], dtype=object)],
            names=["a", "b"],
        )
        y = pd.MultiIndex.from_arrays(
            [pd.Series([r[0] for r in p["right"]], dtype=object),
             pd.Series([r[1] for r in p["right"]], dtype=object)],
            names=["a", "c"],
        )
        return len(x.join(y, how=how))
    x = pd.DataFrame(
        {"a": [r[0] for r in p["left"]], "b": [r[1] for r in p["left"]]}, dtype=object
    ).set_index(["a", "b"])
    y = pd.DataFrame(
        {"a": [r[0] for r in p["right"]], "c": [r[1] for r in p["right"]]}, dtype=object
    ).set_index(["a", "c"])
    if fn == "merge":
        return len(pd.merge(x, y, left_index=True, right_index=True, how=how))
    return len(x.join(y, how=how))
