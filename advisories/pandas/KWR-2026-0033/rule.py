import random


def sample(rng: random.Random):
    kind = rng.choice(["series", "dataframe"])
    axis = 1 if (kind == "dataframe" and rng.random() < 0.4) else 0
    key_type = rng.choice(["int", "float", "date_str", "word_str"])
    if key_type == "int":
        universe = [-5, -1, 0, 1, 3, 5, 8, 15]
    elif key_type == "float":
        universe = [-2.5, 0.0, 1.5, 3.5, 7.25]
    elif key_type == "date_str":
        universe = ["2021-06-01", "2021-06-15", "2021-06-28", "2021-06-29", "2021-07-01", "2021-07-10"]
    else:
        universe = ["a", "b", "d", "f", "m", "z"]

    n = rng.choice([1, 2, 3, 4, 5])
    values = [rng.randint(-5, 25) for _ in range(n)]
    uniq_mode = rng.choice(["one", "one", "inc", "dec"])
    if uniq_mode == "one" or n == 1:
        v = rng.choice(universe[1:-1])
        index = [v] * n
    elif uniq_mode == "inc":
        index = sorted(rng.choice(universe) for _ in range(n))
    else:
        index = sorted((rng.choice(universe) for _ in range(n)), reverse=True)

    bound_mode = rng.choice(["both", "before_only", "after_only", "neither"])
    if bound_mode == "both":
        a, b = sorted([rng.choice(universe), rng.choice(universe)])
        before, after = a, b
    elif bound_mode == "before_only":
        before, after = rng.choice(universe), None
    elif bound_mode == "after_only":
        before, after = None, rng.choice(universe)
    else:
        before, after = None, None
    return {"kind": kind, "axis": axis, "index": index, "values": values, "before": before, "after": after}


def applies(p):
    idx = p["index"]
    if len(idx) <= 1 or len(set(idx)) != 1:
        return False
    v = idx[0]
    lo, hi = p["before"], p["after"]
    if lo is None and hi is None:
        return False
    if lo is not None and hi is None:
        return v != lo
    if lo is None and hi is not None:
        return v != hi
    return lo < hi and lo <= v <= hi


def workaround(p):
    import pandas as pd

    lo, hi = p["before"], p["after"]
    if p["kind"] == "series":
        obj = pd.Series(p["values"], index=p["index"])
        mask = pd.Series(True, index=range(len(obj))).to_numpy()
        if lo is not None:
            mask &= obj.index >= lo
        if hi is not None:
            mask &= obj.index <= hi
        return obj.iloc[mask].tolist()
    if p.get("axis", 0) == 1:
        obj = pd.DataFrame([p["values"]], columns=p["index"])
        mask = pd.Series(True, index=range(obj.shape[1])).to_numpy()
        if lo is not None:
            mask &= obj.columns >= lo
        if hi is not None:
            mask &= obj.columns <= hi
        return obj.iloc[:, mask].iloc[0].tolist()
    obj = pd.DataFrame({"v": p["values"]}, index=p["index"])
    mask = pd.Series(True, index=range(len(obj))).to_numpy()
    if lo is not None:
        mask &= obj.index >= lo
    if hi is not None:
        mask &= obj.index <= hi
    return obj.iloc[mask]["v"].tolist()
