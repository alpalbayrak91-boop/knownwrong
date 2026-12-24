import math
import random


def sample(rng: random.Random):
    ncols = rng.choice([2, 3, 4])
    nrows = rng.randint(2, 3)
    if rng.random() < 0.4:
        dt = rng.choice(["int64", "float64"])
        dtypes = [dt] * ncols
    else:
        dtypes = [rng.choice(["int64", "int32", "float64"]) for _ in range(ncols)]
    cols = [[rng.randint(1, 9) for _ in range(nrows)] for _ in range(ncols)]
    op = rng.choice(["rolling", "rolling", "expanding", "ewm"])
    window = rng.choice([1, 2, 3]) if op == "rolling" else 2
    axis = rng.choice([1, "columns", 0])
    return {"cols": cols, "dtypes": dtypes, "op": op, "window": window, "axis": axis}


def applies(p):
    if p["axis"] not in (1, "columns"):
        return False
    if len(set(p["dtypes"])) < 2:
        return False
    if p["op"] == "rolling" and not (1 < p["window"] <= len(p["cols"])):
        return False
    return True


def workaround(p):
    import pandas as pd

    df = pd.DataFrame({
        f"c{i}": pd.Series(col, dtype=dt)
        for i, (col, dt) in enumerate(zip(p["cols"], p["dtypes"]))
    }).astype("float64")
    op = p["op"]
    if op == "rolling":
        res = df.rolling(p["window"], axis=p["axis"]).sum()
    elif op == "expanding":
        res = df.expanding(axis=p["axis"]).sum()
    else:
        res = df.ewm(span=2, axis=p["axis"]).mean()

    def norm(v):
        if v is None or (isinstance(v, float) and math.isnan(v)):
            return None
        return round(float(v), 6)

    return [[norm(v) for v in row] for row in res.values.tolist()]
