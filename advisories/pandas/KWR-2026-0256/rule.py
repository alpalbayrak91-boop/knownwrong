import random


def sample(rng: random.Random):
    n = rng.randint(3, 6)
    groups = [rng.choice(["a", "b"]) for _ in range(n)]
    target = rng.choice(["series", "frame"])
    method = rng.choice(["sum", "sum", "agg", "transform"])
    min_count = rng.choice([0, 1, 2]) if method == "sum" else 0
    secs = [rng.randint(1, 10) for _ in range(n)]
    mode = rng.choice(["mixed", "none", "all_nat_group"])
    if mode == "mixed":
        secs[rng.randrange(n)] = None
        if rng.random() < 0.35:
            secs[rng.randrange(n)] = None
    elif mode == "all_nat_group":
        g0 = groups[0]
        secs = [None if g == g0 else s for g, s in zip(groups, secs)]
    return {
        "target": target,
        "method": method,
        "groups": groups,
        "secs": secs,
        "min_count": min_count,
    }


def applies(p):
    min_count = p.get("min_count", 0) if p["method"] == "sum" else 0
    for g in set(p["groups"]):
        sub = [s for s, gg in zip(p["secs"], p["groups"]) if gg == g]
        has_nat = any(s is None for s in sub)
        has_valid = any(s is not None for s in sub)
        if has_nat and (has_valid or min_count == 0):
            return True
    return False


def workaround(p):
    import pandas as pd

    df = pd.DataFrame({
        "g": p["groups"],
        "dt": pd.Series([pd.NaT if s is None else pd.Timedelta(seconds=s) for s in p["secs"]], dtype="timedelta64[ns]"),
    })
    min_count = p.get("min_count", 0) if p["method"] == "sum" else 0
    clean = df.dropna(subset=["dt"])
    agg_s = clean.groupby("g")["dt"].sum(min_count=min_count)
    all_groups = sorted(set(p["groups"]))
    fill = 0 if min_count == 0 else None

    def val_for(g):
        if g not in agg_s.index:
            return fill
        v = agg_s.loc[g]
        return None if pd.isna(v) else int(pd.Timedelta(v).value)

    if p["method"] == "transform":
        return [val_for(g) for g in p["groups"]]
    return [val_for(g) for g in all_groups]
