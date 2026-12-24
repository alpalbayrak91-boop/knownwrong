import random


def sample(rng: random.Random):
    dtype = rng.choice(["object", "float64", "Int64", "string", "category", "datetime64"])
    multi_index = rng.random() < 0.15
    future_stack = rng.random() < 0.8
    nrows = rng.randint(1, 5)
    ncols = rng.randint(1, 3)
    cols = [f"c{j}" for j in range(ncols)]
    if dtype in ("object", "string", "category"):
        pool = [None, "a", "b", "c"]
    elif dtype == "float64":
        pool = [None, 1.0, 2.0, 3.0]
    else:
        pool = [None, 1, 2, 3]
    index = [rng.choice(pool) for _ in range(nrows)]
    values = [[rng.randint(0, 9) for _ in range(ncols)] for _ in range(nrows)]
    return {
        "index": index,
        "dtype": dtype,
        "multi_index": multi_index,
        "cols": cols,
        "values": values,
        "future_stack": future_stack,
    }


def applies(p):
    if not p.get("future_stack", True) or p.get("multi_index", False):
        return False
    seen = set()
    seen_na = False
    for v in p["index"]:
        if v is None:
            seen_na = True
        else:
            if seen_na and v not in seen:
                return True
            seen.add(v)
    return False


def workaround(p):
    import numpy as np
    import pandas as pd

    dtype = p.get("dtype", "object")
    raw = p["index"]
    if dtype == "object":
        idx = pd.Index([pd.NA if v is None else v for v in raw], dtype=object)
    elif dtype == "float64":
        idx = pd.Index([np.nan if v is None else float(v) for v in raw], dtype="float64")
    elif dtype == "Int64":
        idx = pd.Index([pd.NA if v is None else int(v) for v in raw], dtype="Int64")
    elif dtype == "string":
        idx = pd.Index([pd.NA if v is None else str(v) for v in raw], dtype="string")
    elif dtype == "category":
        idx = pd.CategoricalIndex([np.nan if v is None else str(v) for v in raw])
    elif dtype == "datetime64":
        idx = pd.DatetimeIndex([pd.NaT if v is None else f"2023-01-0{int(v) + 1}" for v in raw])
    else:
        idx = pd.Index(raw)
    if p.get("multi_index", False):
        idx = pd.MultiIndex.from_arrays([idx, list(range(len(raw)))])
    df = pd.DataFrame(p["values"], index=idx, columns=p["cols"])
    s = df.stack(future_stack=False, dropna=False)
    labels = []
    for v in s.index.get_level_values(0):
        if pd.isna(v):
            labels.append("missing")
        else:
            labels.append(str(v))
    return {"labels": labels, "values": [int(x) for x in s.tolist()]}
