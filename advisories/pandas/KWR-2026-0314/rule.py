import math
import random


def sample(rng: random.Random):
    ncols = rng.choice([2, 3, 4])
    nrows = rng.randint(1, 3)
    if rng.random() < 0.35:
        dt = rng.choice(["int64", "float64", "int32"])
        dtypes = [dt] * ncols
    else:
        dtypes = [rng.choice(["int64", "int32", "int16", "int8", "uint8", "float64"]) for _ in range(ncols)]
    if rng.random() < 0.15:
        v = rng.choice([0, 2, 5])
        cols = [[v for _ in range(nrows)] for _ in range(ncols)]
    else:
        cols = [[rng.randint(0, 9) for _ in range(nrows)] for _ in range(ncols)]
    op = rng.choice(["rolling", "rolling", "expanding", "ewm"])
    window = rng.choice([1, 2, 3]) if op == "rolling" else 2
    axis = rng.choice([1, "columns", 0])
    return {"cols": cols, "dtypes": dtypes, "op": op, "window": window, "axis": axis}


def applies(p):
    if p["axis"] not in (1, "columns"):
        return False
    dtypes = p["dtypes"]
    if len(set(dtypes)) < 2:
        return False
    ncols = len(p["cols"])
    if p["op"] == "rolling" and not (1 < p["window"] <= ncols):
        return False
    nrows = len(p["cols"][0])
    rows = [[float(p["cols"][c][r]) for c in range(ncols)] for r in range(nrows)]
    if p["op"] == "ewm":
        if all(len(set(row)) <= 1 for row in rows):
            return False
    elif p["op"] == "expanding":
        diff_seen = False
        for r in range(nrows):
            for c in range(ncols):
                if any(dtypes[j] != dtypes[c] and rows[r][j] != 0.0 for j in range(c)):
                    diff_seen = True
                    break
            if diff_seen:
                break
        if not diff_seen:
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
