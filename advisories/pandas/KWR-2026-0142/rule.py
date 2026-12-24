import random


def sample(rng: random.Random):
    api = rng.choice(["series", "dataframe", "index"])
    dtype = rng.choice(["uint64", "UInt64", "int64"])
    # Avoid pairing int64 or UInt64 Index with uint64_array (separate bug KWR-2026-0146, unfixed in 1.5.0)
    if dtype == "int64" or (dtype == "UInt64" and api == "index"):
        container = rng.choice(["list", "tuple", "set"])
    else:
        container = rng.choice(["list", "tuple", "set", "uint64_array"])

    regime = rng.choice(["small", "near_2p53", "large_int64", "above_2p63"])
    n_vals = rng.randint(1, 5)
    n_cands = rng.randint(1, 4)
    if regime == "small":
        base = rng.randint(0, 1000)
        values = [base + rng.randint(0, 10) for _ in range(n_vals)]
        candidates = [base + rng.randint(-5 if container != "uint64_array" else 0, 10) for _ in range(n_cands)]
    elif regime == "near_2p53":
        base = 2 ** 53
        values = [base + rng.choice([0, 1, 2, 4, 5]) for _ in range(n_vals)]
        candidates = [base + rng.choice([0, 1, 2, 3, 4]) for _ in range(n_cands)]
        if container != "uint64_array" and rng.random() < 0.25:
            candidates.append(-100)
    elif regime == "large_int64":
        base = rng.randint(2 ** 54, 2 ** 62)
        values = [base + rng.choice([0, 1, 2, 8, 64, 10**6]) for _ in range(n_vals)]
        candidates = [base + rng.choice([0, 1, 2, 16, 128, 10**6]) for _ in range(n_cands)]
    else:
        if dtype == "int64":
            base = 2 ** 63 - 2048
            values = [base + rng.choice([0, 1, 64, 1024]) for _ in range(n_vals)]
        else:
            base = 2 ** 63
            values = [base + rng.choice([0, 1, 64, 2048, -1024]) for _ in range(n_vals)]
        c_pool = [2 ** 63 - 1, 2 ** 63 + 1, 2 ** 63 + 2049, 2 ** 53 + 1]
        if container != "uint64_array" and rng.random() < 0.25:
            c_pool.append(-1)
        candidates = [rng.choice(c_pool) for _ in range(n_cands)]
        if container == "uint64_array":
            candidates = [max(0, c) for c in candidates]

    return {
        "api": api,
        "dtype": dtype,
        "container": container,
        "values": [int(v) for v in values],
        "candidates": [int(c) for c in candidates],
    }


def applies(p):
    if p["dtype"] not in ("uint64", "UInt64"):
        return False
    if p["container"] not in ("list", "tuple", "set"):
        return False
    cands = p["candidates"]
    if not cands:
        return False
    # Out-of-range integers (< -2**63 or >= 2**64) infer object dtype and compare exactly.
    if not all(-(2 ** 63) <= c < 2 ** 64 for c in cands):
        return False
    # All targets in [2**63, 2**64) infer uint64 dtype and compare without float64 rounding.
    if all(c >= 2 ** 63 for c in cands):
        return False
    inferred_float = any(c >= 2 ** 63 for c in cands) and any(c < 2 ** 63 for c in cands)
    cset = set(cands)
    cand_floats = {float(c) for c in cands}
    if p["dtype"] == "UInt64" and p["api"] == "dataframe":
        # UInt64 DataFrame converts its values to object Python ints; mismatch occurs only
        # when targets infer float64 (mixed < 2**63 and >= 2**63) and int-vs-float equality differs.
        if not inferred_float:
            return False
        return any((v in cand_floats) != (v in cset) for v in p["values"])
    return any((float(v) in cand_floats) != (v in cset) for v in p["values"])


def workaround(p):
    import numpy as np
    import pandas as pd
    cands = np.asarray(p["candidates"], dtype=object)
    api = p.get("api", "series")
    dtype = p.get("dtype", "uint64")
    raw = np.array(p["values"], dtype=np.uint64 if dtype in ("uint64", "UInt64") else np.int64)
    if api == "series":
        res = pd.Series(raw, dtype=dtype).astype(object).isin(cands).tolist()
    elif api == "dataframe":
        res = pd.DataFrame({"a": pd.Series(raw, dtype=dtype)}).astype(object).isin(cands)["a"].tolist()
    elif api == "index":
        res = pd.Index(raw, dtype=dtype).astype(object).isin(cands).tolist()
    else:
        raise ValueError(api)
    return [bool(x) for x in res]
