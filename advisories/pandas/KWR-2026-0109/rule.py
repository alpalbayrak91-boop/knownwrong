import random


def sample(rng: random.Random):
    n = rng.randint(1, 8)
    ng = rng.choice([1, 2, 3])
    gpool = rng.sample([-1, 1, 2, 3, 10], ng)
    groups = [rng.choice(gpool) for _ in range(n)]
    dtype = rng.choice(["timedelta", "datetime", "datetime_utc"])
    method = rng.choice(["mean", "agg", "transform", "transform_callable"])
    target = rng.choice(["series", "frame"])
    days = [rng.randint(-50, 50) for _ in range(n)]
    mode = rng.choice(["mixed", "none", "all_nat_group"])
    if mode == "mixed":
        days[rng.randrange(n)] = None
        if n > 2 and rng.random() < 0.35:
            days[rng.randrange(n)] = None
    elif mode == "all_nat_group":
        g_nat = groups[0]
        days = [None if g == g_nat else d for g, d in zip(groups, days)]
    return {
        "target": target,
        "method": method,
        "dtype": dtype,
        "groups": groups,
        "days": days,
    }


def applies(p):
    if p["method"] == "transform_callable":
        return False
    for g in set(p["groups"]):
        sub = [d for d, gg in zip(p["days"], p["groups"]) if gg == g]
        if any(d is None for d in sub) and any(d is not None for d in sub):
            return True
    return False


def workaround(p):
    import pandas as pd

    dtype = p["dtype"]
    days = p["days"]
    if dtype == "timedelta":
        s = pd.Series([pd.NaT if d is None else pd.Timedelta(days=d) for d in days], dtype="timedelta64[ns]")
    elif dtype == "datetime":
        base = pd.Timestamp("2020-01-01")
        s = pd.Series([pd.NaT if d is None else base + pd.Timedelta(days=d) for d in days], dtype="datetime64[ns]")
    else:
        base = pd.Timestamp("2020-01-01", tz="UTC")
        s = pd.Series([pd.NaT if d is None else base + pd.Timedelta(days=d) for d in days])

    df = pd.DataFrame({"g": p["groups"], "x": s})
    gb = df.groupby("g")
    obj = gb["x"] if p["target"] == "series" else gb
    if p["method"] in ("transform", "transform_callable"):
        res = obj.transform(pd.Series.mean)
    else:
        res = obj.agg(pd.Series.mean)
    vals = res["x"].tolist() if p["target"] == "frame" else res.tolist()
    out = []
    for v in vals:
        if pd.isna(v):
            out.append(None)
        elif dtype == "timedelta":
            out.append(int(pd.Timedelta(v).value))
        else:
            out.append(int(pd.Timestamp(v).value))
    return out
