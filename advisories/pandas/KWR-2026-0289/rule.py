import math
import random


def sample(rng: random.Random):
    dtype = rng.choice(["float64", "float32", "float64", "float32", "Float64", "Float32"])
    methods = ["average", "min", "max", "dense"] if dtype.startswith("F") else ["average", "min", "max", "first", "dense"]
    method = rng.choice(methods)
    ascending = rng.choice([True, False])
    na_option = rng.choice(["keep", "keep", "keep", "top", "bottom"])
    axis = rng.choice([0, 1])
    pct = rng.choice([True, False])
    ncols = rng.randint(1, 3)
    nrows = rng.randint(1, 5)
    pool = [-5.0, -1.0, 0.0, 1.0, 2.0, 5.0, float("inf"), float("-inf"), float("nan")]
    weights = [2, 2, 2, 2, 2, 2, 2, 2, 1]
    if rng.random() < 0.75:
        # Avoid separate unfixed pandas 1.3.0+ bugs when NaN and +/-inf appear together
        # (shift/tie-splitting for na_option='keep', and NaN tying with +/-inf for 'top'/'bottom').
        pool = pool[:-1]
        weights = weights[:-1]
    else:
        pool = [-5.0, -1.0, 0.0, 1.0, 2.0, 5.0, float("nan")]
        weights = [2, 2, 2, 2, 2, 2, 2]
    cols = {f"c{j}": rng.choices(pool, weights=weights, k=nrows) for j in range(ncols)}
    return {
        "cols": cols,
        "dtype": dtype,
        "method": method,
        "ascending": ascending,
        "na_option": na_option,
        "axis": axis,
        "pct": pct,
    }


def applies(p):
    if p["na_option"] != "keep":
        return False
    if p["dtype"] not in ("float32", "float64"):
        return False
    bad = float("inf") if p["ascending"] else float("-inf")
    return any(math.isinf(v) and v == bad for values in p["cols"].values() for v in values)


def workaround(p):
    import pandas as pd
    df = pd.DataFrame({k: pd.Series(v, dtype=p["dtype"]) for k, v in p["cols"].items()})
    kw = dict(method=p["method"], ascending=p["ascending"], na_option=p["na_option"], pct=p["pct"])
    if p["axis"] == 0:
        ranked = pd.DataFrame({c: df[c].rank(**kw) for c in df.columns}, index=df.index)
    else:
        rows = [df.iloc[i].rank(**kw) for i in range(len(df))]
        ranked = pd.DataFrame(rows, index=df.index)
    return {
        c: [None if pd.isna(v) else float(v) for v in ranked[c].tolist()]
        for c in ranked.columns
    }
