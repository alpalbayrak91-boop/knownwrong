import random


def sample(rng: random.Random):
    api = rng.choice(["series", "dataframe", "groupby", "rolling", "expanding"])
    if api in ("series", "dataframe"):
        method = rng.choice(["kurt", "kurtosis", "skew"])
    else:
        method = rng.choice(["kurt", "skew"])
    dtype = rng.choice(["float64", "Float64", "int64", "Int64"])

    mode = rng.choice(["const_clean", "const_with_na", "const_nondyadic", "short_const", "spread", "all_na"])
    if dtype in ("int64", "Int64"):
        c = rng.choice([-10, -2, 0, 1, 5, 42, 100])
    else:
        c = rng.choice([-10.0, -2.5, 0.0, 1.0, 5.0, 123.75])

    if mode == "const_clean":
        values = [c] * rng.randint(3, 8)
    elif mode == "const_with_na" and dtype != "int64":
        values = [c] * rng.randint(3, 7)
        for _ in range(rng.randint(1, 2)):
            values.insert(rng.randrange(len(values) + 1), None)
    elif mode == "const_nondyadic" and dtype not in ("int64", "Int64"):
        nd = rng.choice([0.1, 0.3, 0.7, -0.1, 1e12 + 0.1])
        values = [nd] * rng.randint(4, 8)
    elif mode == "short_const":
        values = [c] * rng.randint(1, 3)
    elif mode == "all_na" and dtype != "int64":
        values = [None] * rng.randint(2, 5)
    else:
        n = rng.randint(3, 8)
        if dtype in ("int64", "Int64"):
            values = [rng.randint(-10, 20) for _ in range(n)]
            if len(set(values)) == 1:
                values[-1] += 1
        else:
            values = [round(rng.uniform(-5.0, 10.0), 3) for _ in range(n)]
            if len(set(values)) == 1:
                values[-1] += 1.5
        if dtype != "int64" and rng.random() < 0.25:
            values.insert(rng.randrange(len(values) + 1), None)

    return {"api": api, "method": method, "dtype": dtype, "values": values}


def applies(p):
    xs = [float(v) for v in p["values"] if v is not None]
    min_n = 3 if p["method"] == "skew" else 4
    if len(xs) < min_n:
        return False
    return len(set(xs)) == 1


def workaround(p):
    import pandas as pd
    api = p.get("api", "series")
    method = p.get("method", "kurt")
    dtype = p.get("dtype", "float64")
    s = pd.Series(p["values"], dtype=dtype)
    if s.nunique(dropna=True) <= 1:
        return float("nan")
    if api == "series":
        v = getattr(s, method)()
    elif api == "dataframe":
        v = getattr(pd.DataFrame({"a": s}), method)().iloc[0]
    elif api == "groupby":
        df = pd.DataFrame({"g": [0] * len(s), "a": s})
        v = getattr(df.groupby("g")["a"], method)().iloc[0]
    elif api == "rolling":
        v = getattr(s.rolling(len(s), min_periods=1), method)().iloc[-1]
    elif api == "expanding":
        v = getattr(s.expanding(min_periods=1), method)().iloc[-1]
    else:
        raise ValueError(api)
    return float("nan") if pd.isna(v) else float(v)
