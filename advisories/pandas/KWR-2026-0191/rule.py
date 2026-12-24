import random


def sample(rng: random.Random):
    n = rng.randint(3, 6)
    groups = [rng.choice(["a", "b"]) for _ in range(n)]
    vals = [rng.randint(1, 4) for _ in range(n)]
    return {
        "target": rng.choice(["series", "series", "frame"]),
        "dtype": rng.choice(["datetime", "datetime_utc", "timedelta", "int64", "str"]),
        "func": rng.choice(["nunique", "nunique", "count"]),
        "callable": rng.choice([False, False, True]),
        "groups": groups,
        "vals": vals,
    }


def applies(p):
    if p["target"] != "series":
        return False
    if p["func"] != "nunique" or p["callable"]:
        return False
    return p["dtype"] in ("datetime", "datetime_utc", "timedelta")


def workaround(p):
    import pandas as pd

    vals, dtype = p["vals"], p["dtype"]
    if dtype == "datetime":
        base = pd.Timestamp("2020-01-01")
        s = pd.Series([base + pd.Timedelta(days=v) for v in vals], dtype="datetime64[ns]")
    elif dtype == "datetime_utc":
        base = pd.Timestamp("2020-01-01", tz="UTC")
        s = pd.Series([base + pd.Timedelta(days=v) for v in vals])
    elif dtype == "timedelta":
        s = pd.Series([pd.Timedelta(days=v) for v in vals], dtype="timedelta64[ns]")
    elif dtype == "int64":
        s = pd.Series(vals, dtype="int64")
    else:
        s = pd.Series([f"v{v}" for v in vals], dtype="object")

    df = pd.DataFrame({"g": p["groups"], "v": s})
    gb = df.groupby("g")
    obj = gb["v"] if p["target"] == "series" else gb
    res = obj.transform(lambda x: getattr(x, p["func"])())
    col = res["v"] if p["target"] == "frame" else res
    return [int(x) for x in col.tolist()]
