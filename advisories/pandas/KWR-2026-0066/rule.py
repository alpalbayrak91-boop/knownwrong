import random


def sample(rng: random.Random):
    api = rng.choice(["series", "dataframe", "groupby", "rolling", "expanding"])
    if api in ("series", "dataframe"):
        method = rng.choice(["kurt", "kurtosis", "skew"])
    else:
        method = rng.choice(["kurt", "skew"])
    dtype = rng.choice(["float64", "int64", "Float64"])
    if api in ("rolling", "expanding") and dtype == "Float64":
        dtype = "float64"
    n = rng.randint(2, 7)
    is_const = rng.random() < 0.5
    if is_const:
        val = rng.choice([-10, -2, 0, 1, 5, 100])
        values = [val if dtype == "int64" else float(val)] * n
    else:
        values = [rng.choice([-5, -1, 0, 2, 4, 10]) for _ in range(n)]
        if dtype != "int64":
            values = [float(v) for v in values]
    if dtype != "int64" and api not in ("rolling", "expanding") and rng.random() < 0.2:
        values.append(None)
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
        v = getattr(s.rolling(len(s)), method)().iloc[-1]
    elif api == "expanding":
        v = getattr(s.expanding(len(s)), method)().iloc[-1]
    else:
        raise ValueError(api)
    return float("nan") if pd.isna(v) else float(v)
