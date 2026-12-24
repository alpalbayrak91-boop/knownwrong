import random


def _f32_exact(x: int) -> float:
    sign = -1 if x < 0 else 1
    ax = abs(x)
    if ax < (1 << 24):
        return float(sign * ax)
    shift = ax.bit_length() - 24
    return float(sign * ((ax >> shift) << shift))


def _f64_exact(x: int) -> float:
    return float(int(float(x)))


def _cast(x: int, dt: str):
    if dt in ("float64", "Float64"):
        return _f64_exact(x)
    if dt == "float32":
        return _f32_exact(x)
    if dt in ("uint64", "UInt64"):
        return int(max(0, min(2**64 - 1, abs(x))))
    if dt in ("int64", "Int64"):
        return int(max(-(2**63), min(2**63 - 1, x)))
    if dt == "int32":
        return int(max(-(2**31), min(2**31 - 1, x)))
    if dt == "uint32":
        return int(max(0, min(2**32 - 1, abs(x))))
    return int(x)


def sample(rng: random.Random):
    api = rng.choice(["series", "dataframe", "index"])
    dtype = rng.choice(["int64", "uint64", "Int64", "UInt64", "float64", "Float64", "float32", "int32"])
    target_dtype = rng.choice(["int64", "uint64", "float64", "float32", "int32", "uint32"])
    regime = rng.choice(["small", "near_2p53_pos", "near_2p53_neg", "large_pos", "large_neg", "near_2p63"])
    n_vals = rng.randint(1, 4)
    n_targs = rng.randint(1, 4)
    if regime == "small":
        base = rng.randint(0, 1000)
        raw_v = [base + rng.randint(0, 10) for _ in range(n_vals)]
        raw_t = [base + rng.randint(0, 10) for _ in range(n_targs)]
    elif regime == "near_2p53_pos":
        base = 2 ** 53
        raw_v = [base + rng.choice([0, 1, 2, 4, 5]) for _ in range(n_vals)]
        raw_t = [base + rng.choice([0, 1, 2, 3, 4]) for _ in range(n_targs)]
    elif regime == "near_2p53_neg":
        base = -(2 ** 53)
        raw_v = [base - rng.choice([0, 1, 2, 3]) for _ in range(n_vals)]
        raw_t = [base - rng.choice([0, 1, 2, 4]) for _ in range(n_targs)]
    elif regime == "large_pos":
        base = (rng.randint(2 ** 54, 2 ** 61) >> 12) << 12
        raw_v = [base + rng.choice([0, 1, 2, 64]) for _ in range(n_vals)]
        raw_t = [base + rng.choice([0, 1, 3, 128]) for _ in range(n_targs)]
    elif regime == "large_neg":
        base = -((rng.randint(2 ** 54, 2 ** 61) >> 12) << 12)
        raw_v = [base - rng.choice([0, 1, 3, 64]) for _ in range(n_vals)]
        raw_t = [base - rng.choice([0, 2, 64]) for _ in range(n_targs)]
    else:
        base = 2 ** 63
        raw_v = [base + rng.choice([-1, 0, 1, 63]) for _ in range(n_vals)]
        raw_t = [base + rng.choice([-1, 0, 2, 64]) for _ in range(n_targs)]

    values = [_cast(x, dtype) for x in raw_v]
    targets = [_cast(x, target_dtype) for x in raw_t]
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
    int64_types = {"int64", "uint64"}
    float_types = {"float64", "float32"}
    is_lossy_pair = (
        (d1 in int64_types and d2 in int64_types and d1 != d2)
        or (d1 in int64_types and d2 in float_types)
        or (d1 in float_types and d2 in int64_types)
    )
    if not is_lossy_pair:
        return False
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
    dtype = p["dtype"]
    low = dtype.lower()
    if low == "uint64":
        raw_v = np.array(p["values"], dtype=np.uint64)
    elif low == "int64":
        raw_v = np.array(p["values"], dtype=np.int64)
    elif low == "uint32":
        raw_v = np.array(p["values"], dtype=np.uint32)
    elif low == "int32":
        raw_v = np.array(p["values"], dtype=np.int32)
    elif low == "float32":
        raw_v = np.array(p["values"], dtype=np.float32)
    else:
        raw_v = np.array(p["values"], dtype=np.float64)

    tlow = p["target_dtype"].lower()
    t_dt = getattr(np, tlow)
    targets = np.array(p["targets"], dtype=t_dt).astype(object)
    if api == "series":
        res = pd.Series(raw_v, dtype=dtype).astype(object).isin(targets).tolist()
    elif api == "dataframe":
        res = pd.DataFrame({"a": pd.Series(raw_v, dtype=dtype)}).astype(object).isin(targets)["a"].tolist()
    elif api == "index":
        res = pd.Index(raw_v, dtype=dtype).astype(object).isin(targets).tolist()
    else:
        raise ValueError(api)
    return [bool(x) for x in res]
