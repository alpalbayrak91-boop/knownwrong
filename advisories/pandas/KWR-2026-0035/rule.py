import random


def sample(rng: random.Random):
    op = rng.choice(["max", "min", "sum", "mean", "count", "std", "var"])
    unit = rng.choice(["s", "ms", "us", "ns"])
    days = rng.choice([1, 2, 4, 6, 8, 10])
    window_days = rng.choice([1, 2, 3, 4, 12])
    return {
        "unit": unit,
        "window_days": window_days,
        "days": days,
        "op": op,
        "container": rng.choice(["series", "df_index", "df_on"]),
        "win_type": rng.choice(["timedelta", "str"]),
        "tz": rng.choice([None, "UTC"]),
    }


def applies(p):
    return p["unit"] != "ns" and p["days"] > p["window_days"]


def workaround(p):
    import pandas as pd
    dates = pd.date_range("2023-01-01", periods=p["days"], freq="1D", tz=p.get("tz")).as_unit("ns")
    if p["op"] == "min":
        vals = [0.0] + [1.0] * (p["days"] - 1)
    else:
        vals = [1.0] + [0.0] * (p["days"] - 1)
    win = pd.Timedelta(days=p["window_days"]) if p.get("win_type", "timedelta") == "timedelta" else f"{p['window_days']}D"
    container = p.get("container", "series")
    if container == "series":
        obj = pd.Series(vals, index=dates, dtype="float64")
        res = getattr(obj.rolling(win), p["op"])()
    elif container == "df_index":
        obj = pd.DataFrame({"x": vals}, index=dates, dtype="float64")
        res = getattr(obj.rolling(win), p["op"])()["x"]
    else:
        obj = pd.DataFrame({"ts": dates, "x": pd.Series(vals, dtype="float64")})
        res = getattr(obj.rolling(win, on="ts"), p["op"])()["x"]
    return [None if (v != v) else float(v) for v in res.tolist()]
