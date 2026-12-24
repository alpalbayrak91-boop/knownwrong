import math
import random


def sample(rng: random.Random):
    ncols = rng.choice([2, 3, 4])
    nrows = rng.randint(1, 3)
    mode = rng.choice(["mixed", "same_consolidated", "same_unconsolidated"])
    if mode == "mixed":
        dtypes = [rng.choice(["int64", "int32", "uint8", "float64", "float32"]) for _ in range(ncols)]
        unconsolidated = False
    elif mode == "same_consolidated":
        dt = rng.choice(["int64", "int32", "float64"])
        dtypes = [dt] * ncols
        unconsolidated = False
    else:
        dt = rng.choice(["int64", "uint8", "float64"])
        dtypes = [dt] * ncols
        unconsolidated = True
    cols = [[rng.randint(0, 9) for _ in range(nrows)] for _ in range(ncols)]
    periods = rng.randint(-ncols, ncols)
    axis = rng.choice([1, "columns", 0])
    fill_value = rng.choice([None, 0, -1, 99])
    return {
        "cols": cols,
        "dtypes": dtypes,
        "unconsolidated": unconsolidated,
        "periods": periods,
        "axis": axis,
        "fill_value": fill_value,
    }


def applies(p):
    if p["axis"] not in (1, "columns"):
        return False
    ncols = len(p["cols"])
    k = p["periods"]
    if k == 0 or abs(k) >= ncols:
        return False
    if not p["unconsolidated"] and len(set(p["dtypes"])) < 2:
        return False
    return True


def workaround(p):
    import pandas as pd

    if p["unconsolidated"]:
        parts = [
            pd.DataFrame({f"c{i}": pd.Series(col, dtype=dt)})
            for i, (col, dt) in enumerate(zip(p["cols"], p["dtypes"]))
        ]
        df = pd.concat(parts, axis=1)
    else:
        df = pd.DataFrame({
            f"c{i}": pd.Series(col, dtype=dt)
            for i, (col, dt) in enumerate(zip(p["cols"], p["dtypes"]))
        })
    kw = {}
    if p["fill_value"] is not None:
        kw["fill_value"] = p["fill_value"]
    if p["axis"] in (1, "columns"):
        res = df.T.shift(p["periods"], axis=0, **kw).T
    else:
        res = df.shift(p["periods"], axis=0, **kw)

    def norm(v):
        if v is None or (isinstance(v, float) and math.isnan(v)):
            return None
        return float(v)

    return [[norm(v) for v in row] for row in res.values.tolist()]
