import random


def sample(rng: random.Random):
    n = rng.randint(3, 6)
    groups = [rng.choice([1, 2]) for _ in range(n)]
    dtype = rng.choice(["Int64", "UInt64", "int64", "uint64"])
    target = rng.choice(["series", "frame"])
    method = rng.choice(["direct", "agg", "transform"])
    op = rng.choice(["min", "max"])
    if dtype in ("UInt64", "uint64"):
        pool = [10, 2**53 - 1, 2**53 + 1, 2**53 + 2, 2**53 + 3, 2**62 + 1, 2**62 + 3]
    else:
        pool = [-(2**53 + 3), -(2**53 + 1), -10, 10, 2**53 - 1, 2**53 + 1, 2**53 + 2, 2**53 + 3, 2**62 + 1]
    values = [rng.choice(pool) for _ in range(n)]
    if dtype in ("Int64", "UInt64") and rng.random() < 0.45:
        values[rng.randrange(n)] = None
    return {
        "target": target,
        "method": method,
        "op": op,
        "dtype": dtype,
        "groups": groups,
        "values": values,
    }


def applies(p):
    if p["dtype"] not in ("Int64", "UInt64"):
        return False
    groups, vals, op = p["groups"], p["values"], p["op"]
    for g in set(groups):
        present = [v for v, gg in zip(vals, groups) if gg == g and v is not None]
        if not present:
            continue
        ext = min(present) if op == "min" else max(present)
        if int(float(ext)) != ext:
            return True
    return False


def workaround(p):
    import pandas as pd

    df = pd.DataFrame({"g": p["groups"], "v": pd.array(p["values"], dtype=p["dtype"])})
    np_dtype = "uint64" if p["dtype"] in ("UInt64", "uint64") else "int64"
    clean = df.dropna(subset=["v"]).copy()
    clean["v"] = clean["v"].astype(np_dtype)
    agg_s = getattr(clean.groupby("g")["v"], p["op"])()
    all_groups = sorted(set(p["groups"]))
    if p["method"] == "transform":
        return [None if g not in agg_s.index else int(agg_s.loc[g]) for g in p["groups"]]
    return [None if g not in agg_s.index else int(agg_s.loc[g]) for g in all_groups]
