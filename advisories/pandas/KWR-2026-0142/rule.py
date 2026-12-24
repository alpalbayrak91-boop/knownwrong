import random


def sample(rng: random.Random):
    api = rng.choice(["series", "dataframe", "index"])
    dtype = rng.choice(["uint64", "UInt64", "uint64", "int64"])
    if api == "index" and dtype == "UInt64":
        dtype = "uint64"
    # Avoid pairing int64 with uint64_array (separate bug KWR-2026-0146, unfixed in 1.5.0)
    if dtype == "int64":
        container = rng.choice(["list", "tuple", "set"])
    else:
        container = rng.choice(["list", "tuple", "set", "uint64_array"])
    regime = rng.choice(["small", "near_2p53", "large_int64"])
    n_vals = rng.randint(1, 5)
    n_cands = rng.randint(1, 4)
    if regime == "small":
        base = rng.randint(0, 1000)
        values = [base + rng.randint(0, 10) for _ in range(n_vals)]
        candidates = [base + rng.randint(0, 10) for _ in range(n_cands)]
    elif regime == "near_2p53":
        base = 2 ** 53
        values = [base + rng.choice([0, 1, 2, 4, 5]) for _ in range(n_vals)]
        candidates = [base + rng.choice([0, 1, 2, 3, 4]) for _ in range(n_cands)]
    else:
        base = rng.randint(2 ** 54, 2 ** 62)
        values = [base + rng.choice([0, 1, 2, 8, 64, 10**6]) for _ in range(n_vals)]
        candidates = [base + rng.choice([0, 1, 2, 16, 128, 10**6]) for _ in range(n_cands)]
    return {
        "api": api,
        "dtype": dtype,
        "container": container,
        "values": values,
        "candidates": candidates,
    }


def applies(p):
    if p["dtype"] == "UInt64" and p["api"] != "series":
        return False
    if p["dtype"] not in ("uint64", "UInt64"):
        return False
    if p["container"] not in ("list", "tuple", "set"):
        return False
    if not p["candidates"]:
        return False
    if not all(-(2 ** 63) <= c < 2 ** 63 for c in p["candidates"]):
        return False
    cset = set(p["candidates"])
    cand_floats = {float(c) for c in p["candidates"]}
    return any(v not in cset and float(v) in cand_floats for v in p["values"])


def workaround(p):
    import numpy as np
    import pandas as pd
    cands = np.array(p["candidates"], dtype=object)
    api = p.get("api", "series")
    dtype = p.get("dtype", "uint64")
    if api == "series":
        res = pd.Series(p["values"], dtype=dtype).isin(cands).tolist()
    elif api == "dataframe":
        res = pd.DataFrame({"a": pd.Series(p["values"], dtype=dtype)}).isin(cands)["a"].tolist()
    elif api == "index":
        res = pd.Index(p["values"], dtype=dtype).isin(cands).tolist()
    else:
        raise ValueError(api)
    return [bool(x) for x in res]
