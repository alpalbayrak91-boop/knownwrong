import random


def sample(rng: random.Random):
    op = rng.choice(["ewm_mean", "rolling_sum", "expanding_sum", "select_dtypes"])
    if op == "select_dtypes":
        dtypes = {
            "a": rng.choice(["float64", "int64"]),
            "b": rng.choice(["float32", "Float32", "float64", "int64"]),
            "c": rng.choice(["int64", "float64"]),
        }
        return {
            "op": "select_dtypes",
            "dtypes": dtypes,
            "mode": rng.choice(["include", "exclude"]),
            "target": rng.choice(["float", "float", "floating"]),
        }
    rows = rng.randint(1, 3)
    cols = rng.randint(2, 4)
    data = [[float(rng.randint(-3, 5)) for _ in range(cols)] for _ in range(rows)]
    dtype = rng.choice(["float32", "Float32", "float16", "float64", "int64"])
    axis = rng.choice([0, 1, 1])
    if op == "ewm_mean":
        return {"op": op, "data": data, "dtype": dtype, "axis": axis, "alpha": rng.choice([0.25, 0.5, 0.75]), "adjust": rng.choice([True, False])}
    if op == "rolling_sum":
        return {"op": op, "data": data, "dtype": dtype, "axis": axis, "window": rng.randint(1, cols)}
    return {"op": op, "data": data, "dtype": dtype, "axis": axis}


def applies(p):
    if p["op"] == "select_dtypes":
        return p["target"] == "float" and any(v in ("float32", "Float32") for v in p["dtypes"].values())
    return p["axis"] == 1 and p["dtype"] in ("float32", "Float32", "float16")


def workaround(p):
    import inspect
    import pandas as pd

    op = p["op"]
    if op == "select_dtypes":
        df = pd.DataFrame({k: pd.Series([1.0, 2.0], dtype=v) if v != "int64" else pd.Series([1, 2], dtype=v)
                           for k, v in p["dtypes"].items()})
        target = "floating" if p["target"] == "float" else p["target"]
        if p["mode"] == "include":
            cols = [c for c in df.select_dtypes(include=target).columns if str(df[c].dtype) != "float16"]
            return cols
        cols = [c for c in df.columns if c not in df.select_dtypes(include=target).columns or str(df[c].dtype) == "float16"]
        return cols

    df = pd.DataFrame(p["data"]).astype("float64")
    axis = p["axis"]
    if op == "ewm_mean":
        kw = {"alpha": p["alpha"], "adjust": p["adjust"]}
        if axis == 0:
            r = df.ewm(**kw).mean()
        elif "axis" in inspect.signature(pd.DataFrame.ewm).parameters:
            r = df.ewm(axis=1, **kw).mean()
        else:
            r = df.T.ewm(**kw).mean().T
    elif op == "rolling_sum":
        w = p["window"]
        if axis == 0:
            r = df.rolling(w).sum()
        elif "axis" in inspect.signature(pd.DataFrame.rolling).parameters:
            r = df.rolling(w, axis=1).sum()
        else:
            r = df.T.rolling(w).sum().T
    else:
        if axis == 0:
            r = df.expanding().sum()
        elif "axis" in inspect.signature(pd.DataFrame.expanding).parameters:
            r = df.expanding(axis=1).sum()
        else:
            r = df.T.expanding().sum().T
    return [[None if pd.isna(v) else float(v) for v in row] for row in r.to_numpy().tolist()]
