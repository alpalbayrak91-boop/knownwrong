import random


def sample(rng: random.Random):
    kind = rng.choice(["rolling", "expanding", "groupby_rolling", "groupby_expanding"])
    container = "df" if kind.startswith("groupby") else rng.choice(["series", "df"])
    ddof = rng.choice([0, 1, 2, 3])
    dtype = rng.choice(["float64", "int64", "float32", "Float64"])
    window = rng.choice([1, 2, 3, 4, 5])
    if kind.endswith("rolling"):
        mp_choices = [None] + [m for m in [1, 2, 3] if m <= window]
    else:
        mp_choices = [None, 1, 2, 3]
    min_periods = rng.choice(mp_choices)
    length = rng.randint(max(1, window), 6)
    if rng.random() < 0.25:
        c = rng.randint(-10, 10) if dtype == "int64" else round(rng.uniform(-10.0, 10.0), 2)
        values = [c] * length
    else:
        if dtype == "int64":
            values = [rng.randint(-10, 10) for _ in range(length)]
        else:
            values = [round(rng.uniform(-10.0, 10.0), 2) for _ in range(length)]
    if dtype != "int64" and rng.random() < 0.2:
        values[rng.randrange(length)] = None
    return {
        "values": values,
        "window": window,
        "ddof": ddof,
        "kind": kind,
        "container": container,
        "min_periods": min_periods,
        "dtype": dtype,
    }


def applies(p):
    kind = p.get("kind", "rolling")
    ddof = p.get("ddof", 1)
    vals = p["values"]
    if kind in ("expanding", "groupby_expanding"):
        window_slice = vals
        minp = 1 if p.get("min_periods") is None else p["min_periods"]
    else:
        w = p["window"]
        window_slice = vals[-w:]
        minp = w if p.get("min_periods") is None else p["min_periods"]
    clean = [float(x) for x in window_slice if x is not None]
    n = len(clean)
    if n < minp or n == 0:
        return False
    if ddof == 0 and n == 1:
        return True
    if n >= 2 and n >= ddof and len(set(clean)) > 1:
        return True
    return False


def workaround(p):
    import pandas as pd
    dtype = p.get("dtype", "float64")
    kind = p.get("kind", "rolling")
    container = p.get("container", "series")
    minp = p.get("min_periods")
    ddof = p.get("ddof", 1)
    vals = p["values"]
    if kind in ("groupby_rolling", "groupby_expanding"):
        df = pd.DataFrame({"g": ["a"] * len(vals), "x": pd.Series(vals, dtype=dtype)})
        gb = df.groupby("g")
        w = gb.rolling(p["window"], min_periods=minp) if kind == "groupby_rolling" else gb.expanding(min_periods=1 if minp is None else minp)
        r = (w.std(ddof=ddof) / w.count() ** 0.5)["x"]
    else:
        obj = pd.DataFrame({"x": pd.Series(vals, dtype=dtype)}) if container == "df" else pd.Series(vals, dtype=dtype)
        w = obj.rolling(p["window"], min_periods=minp) if kind == "rolling" else obj.expanding(min_periods=1 if minp is None else minp)
        r = w.std(ddof=ddof) / w.count() ** 0.5
        if container == "df":
            r = r["x"]
    val = r.iloc[-1]
    return None if (val != val) else float(val)
