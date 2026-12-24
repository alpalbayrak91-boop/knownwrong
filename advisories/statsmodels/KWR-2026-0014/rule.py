import random


def sample(rng: random.Random):
    fn = rng.choice(["describe", "Description"])
    container = rng.choice(["list", "array", "series", "dataframe"])
    stats = rng.choice([None, ["std_err"], ["ci"], ["std"], ["mean", "median"], ["std_err", "mean"]])
    alpha = rng.choice([0.05, 0.10, 0.01])
    use_t = rng.choice([False, True])
    if rng.random() < 0.15:
        val = rng.choice([-3.0, 0.0, 5.0])
        data = [val] * rng.randint(2, 6)
    elif rng.random() < 0.15:
        data = [rng.uniform(-10.0, 10.0)]
    else:
        n = rng.randint(2, 8)
        data = [round(rng.uniform(-20.0, 20.0), 3) for _ in range(n)]
    n_miss = rng.choice([0, 0, 1, 2])
    for _ in range(n_miss):
        data.insert(rng.randrange(len(data) + 1), None)
    return {"fn": fn, "container": container, "data": data, "stats": stats, "alpha": alpha, "use_t": use_t}


def applies(p):
    stats = p["stats"]
    if stats is not None and not any(s in ("std_err", "ci") for s in stats):
        return False
    vals = [float(v) for v in p["data"] if v is not None]
    if len(vals) < 2:
        return False
    return len(set(vals)) > 1


def workaround(p):
    import math as _math
    import numpy as np
    import pandas as pd
    from scipy import stats as scipy_stats
    from statsmodels.stats.descriptivestats import Description, describe

    raw = [float("nan") if v is None else float(v) for v in p["data"]]
    c = p["container"]
    if c == "array":
        data = np.array(raw, dtype=float)
    elif c == "series":
        data = pd.Series(raw, dtype=float)
    elif c == "dataframe":
        data = pd.DataFrame({"x": raw}, dtype=float)
    else:
        data = raw

    stats = p["stats"]
    alpha = p.get("alpha", 0.05)
    use_t = p.get("use_t", False)
    want_stats = None if stats is None else list(dict.fromkeys(list(stats) + ["nobs", "missing", "mean", "std"]))
    if p["fn"] == "Description":
        frame = Description(data, want_stats, alpha=alpha, use_t=use_t).frame
    else:
        frame = describe(data, want_stats, alpha=alpha, use_t=use_t)
    col = frame.columns[0]
    count = float(frame.loc["nobs", col]) - float(frame.loc["missing", col])
    std = float(frame.loc["std", col])
    std_err = std / _math.sqrt(count) if count > 1 else float("nan")
    mean = float(frame.loc["mean", col])
    q = float(scipy_stats.t.ppf(1.0 - alpha / 2.0, count - 1) if use_t and count > 1 else scipy_stats.norm.ppf(1.0 - alpha / 2.0))
    keys = ["mean", "std_err", "upper_ci", "lower_ci", "std", "median"]
    if stats is not None:
        keys = []
        for s in stats:
            if s == "ci":
                keys.extend(["upper_ci", "lower_ci"])
            elif s in ("mean", "std_err", "std", "median"):
                keys.append(s)
    out = {}
    for k in keys:
        if k == "std_err":
            out[k] = std_err
        elif k == "upper_ci":
            out[k] = mean + q * std_err
        elif k == "lower_ci":
            out[k] = mean - q * std_err
        elif k in frame.index:
            out[k] = float(frame.loc[k, col])
    return out
