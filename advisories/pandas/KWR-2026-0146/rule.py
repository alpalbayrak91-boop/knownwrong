import random


def sample(rng: random.Random):
    api = rng.choice(["series", "dataframe", "index"])
    dtype = rng.choice(["int64", "uint64", "Int64", "UInt64", "float64"])
    if api == "index" and dtype in ("Int64", "UInt64"):
        dtype = dtype.lower()
    target_dtype = rng.choice(["int64", "uint64", "float64"])
    regime = rng.choice(["small", "near_2p53", "large"])
    n_vals = rng.randint(1, 5)
    n_targs = rng.randint(1, 4)
    if regime == "small":
        base = rng.randint(0, 1000)
        raw_v = [base + rng.randint(0, 10) for _ in range(n_vals)]
        raw_t = [base + rng.randint(0, 10) for _ in range(n_targs)]
    elif regime == "near_2p53":
        base = 2 ** 53
        raw_v = [base + rng.choice([0, 1, 2, 4, 5]) for _ in range(n_vals)]
        raw_t = [base + rng.choice([0, 1, 2, 3, 4]) for _ in range(n_targs)]
    else:
        base = rng.randint(2 ** 54, 2 ** 62)
        raw_v = [base + rng.choice([0, 1, 2, 8, 64, 10**6]) for _ in range(n_vals)]
        raw_t = [base + rng.choice([0, 1, 2, 16, 128, 10**6]) for _ in range(n_targs)]
    values = [float(x) for x in raw_v] if dtype == "float64" else raw_v
    targets = [float(x) for x in raw_t] if target_dtype == "float64" else raw_t
    return {
        "api": api,
        "dtype": dtype,
        "values": values,
        "targets": targets,
        "target_dtype": target_dtype,
    }


def _exact_eq(v, t):
    if isinstance(v, float) and isinstance(t, int):
        return v.is_integer() and int(v) == t
    if isinstance(v, int) and isinstance(t, float):
        return t.is_integer() and v == int(t)
    return v == t


def applies(p):
    d1 = p["dtype"].lower()
    d2 = p["target_dtype"].lower()
    lossy_pairs = {
        ("int64", "uint64"), ("uint64", "int64"),
        ("int64", "float64"), ("float64", "int64"),
        ("uint64", "float64"), ("float64", "uint64"),
    }
    if (d1, d2) not in lossy_pairs:
        return False
    # In float64 common dtype, v matches t iff float(v) == float(t)
    t_floats = {float(t) for t in p["targets"]}
    for v in p["values"]:
        exact_hit = any(_exact_eq(v, t) for t in p["targets"])
        if not exact_hit and float(v) in t_floats:
            return True
    return False


def workaround(p):
    import numpy as np
    import pandas as pd
    api = p.get("api", "series")
    targets = np.array(p["targets"], dtype=p["target_dtype"]).astype(object)
    if api == "series":
        res = pd.Series(p["values"], dtype=p["dtype"]).astype(object).isin(targets).tolist()
    elif api == "dataframe":
        res = pd.DataFrame({"a": pd.Series(p["values"], dtype=p["dtype"])}).astype(object).isin(targets)["a"].tolist()
    elif api == "index":
        res = pd.Index(p["values"], dtype=p["dtype"]).astype(object).isin(targets).tolist()
    else:
        raise ValueError(api)
    return [bool(x) for x in res]
