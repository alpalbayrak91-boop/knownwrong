"""describe() and Description compute std_err as std / n instead of std / sqrt(n), which also skews ci."""
import math
from statistics import NormalDist


def _t_critical(df, alpha):
    lo, hi = 0.0, 1000.0
    for _ in range(120):
        mid = 0.5 * (lo + hi)
        x = df / (df + mid * mid)
        sf = _regularized_beta(0.5 * df, 0.5, x)
        if sf > alpha:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def _regularized_beta(a, b, x):
    if x <= 0.0:
        return 0.0
    if x >= 1.0:
        return 1.0
    log_beta = math.lgamma(a) + math.lgamma(b) - math.lgamma(a + b)
    front = math.exp(a * math.log(x) + b * math.log1p(-x) - log_beta)
    if x < (a + 1.0) / (a + b + 2.0):
        return front * _beta_cf(a, b, x) / a
    return 1.0 - front * _beta_cf(b, a, 1.0 - x) / b


def _beta_cf(a, b, x):
    tiny = 1e-300
    qab, qap, qam = a + b, a + 1.0, a - 1.0
    c = 1.0
    d = 1.0 - qab * x / qap
    if abs(d) < tiny:
        d = tiny
    d = 1.0 / d
    h = d
    for m in range(1, 201):
        m2 = 2 * m
        aa = m * (b - m) * x / ((qam + m2) * (a + m2))
        d = 1.0 + aa * d
        if abs(d) < tiny:
            d = tiny
        c = 1.0 + aa / c
        if abs(c) < tiny:
            c = tiny
        d = 1.0 / d
        h *= d * c
        aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))
        d = 1.0 + aa * d
        if abs(d) < tiny:
            d = tiny
        c = 1.0 + aa / c
        if abs(c) < tiny:
            c = tiny
        d = 1.0 / d
        delta = d * c
        h *= delta
        if abs(delta - 1.0) < 3e-16:
            break
    return h


def cases():
    return [
        ("describe default stats, four ints", True,
         {"fn": "describe", "container": "list", "data": [0, 1, 2, 3], "stats": None, "alpha": 0.05, "use_t": False}),
        ("Description default stats, five floats, use_t=True", True,
         {"fn": "Description", "container": "series", "data": [2.0, 4.0, 4.0, 4.0, 5.0], "stats": None, "alpha": 0.05, "use_t": True}),
        ("describe explicit std_err, two values", True,
         {"fn": "describe", "container": "array", "data": [1.0, 3.0], "stats": ["std_err"], "alpha": 0.05, "use_t": False}),
        ("describe explicit ci, missing values", True,
         {"fn": "describe", "container": "series", "data": [1.0, 2.0, 3.0, None, None], "stats": ["ci"], "alpha": 0.05, "use_t": False}),
        ("describe dataframe with NaN, default stats", True,
         {"fn": "describe", "container": "dataframe", "data": [1.0, 3.0, 5.0, None], "stats": None, "alpha": 0.10, "use_t": True}),
        ("std itself is unaffected", False,
         {"fn": "describe", "container": "list", "data": [0, 1, 2, 3], "stats": ["std"], "alpha": 0.05, "use_t": False}),
        ("mean and median are unaffected", False,
         {"fn": "describe", "container": "array", "data": [0, 1, 2, 3], "stats": ["mean", "median"], "alpha": 0.05, "use_t": False}),
        ("std_err with one observation is NaN", False,
         {"fn": "describe", "container": "list", "data": [7.0], "stats": ["std_err"], "alpha": 0.05, "use_t": False}),
        ("std_err with one non-missing observation is NaN", False,
         {"fn": "Description", "container": "series", "data": [7.0, None], "stats": ["std_err"], "alpha": 0.05, "use_t": False}),
        ("std_err of a constant sample is zero", False,
         {"fn": "describe", "container": "list", "data": [5.0, 5.0, 5.0, 5.0], "stats": ["std_err", "ci"], "alpha": 0.05, "use_t": False}),
    ]


def _make_data(p):
    import numpy as np
    import pandas as pd

    raw = [float("nan") if v is None else float(v) for v in p["data"]]
    c = p["container"]
    if c == "array":
        return np.array(raw, dtype=float)
    if c == "series":
        return pd.Series(raw, dtype=float)
    if c == "dataframe":
        return pd.DataFrame({"x": raw}, dtype=float)
    return raw


def _extract(frame, stats):
    col = frame.columns[0]
    keys = ["mean", "std_err", "upper_ci", "lower_ci", "std", "median"]
    if stats is not None:
        want = []
        for s in stats:
            if s == "ci":
                want.extend(["upper_ci", "lower_ci"])
            elif s in keys:
                want.append(s)
        keys = want
    return {k: float(frame.loc[k, col]) for k in keys if k in frame.index}


def observed(p):
    from statsmodels.stats.descriptivestats import Description, describe

    data = _make_data(p)
    stats = p["stats"]
    alpha = p.get("alpha", 0.05)
    use_t = p.get("use_t", False)
    if p["fn"] == "Description":
        frame = Description(data, stats, alpha=alpha, use_t=use_t).frame
    else:
        frame = describe(data, stats, alpha=alpha, use_t=use_t)
    return _extract(frame, stats)


def expected(p):
    vals = sorted(float(v) for v in p["data"] if v is not None)
    n = len(vals)
    alpha = p.get("alpha", 0.05)
    use_t = p.get("use_t", False)
    if n == 0:
        mean = std = std_err = upper = lower = median = float("nan")
    elif n == 1:
        mean = median = vals[0]
        std = std_err = upper = lower = float("nan")
    else:
        mean = sum(vals) / n
        median = vals[n // 2] if n % 2 else 0.5 * (vals[n // 2 - 1] + vals[n // 2])
        var = sum((v - mean) ** 2 for v in vals) / (n - 1)
        std = math.sqrt(var)
        std_err = std / math.sqrt(n)
        q = _t_critical(n - 1, alpha) if use_t else NormalDist().inv_cdf(1.0 - alpha / 2.0)
        upper = mean + q * std_err
        lower = mean - q * std_err
    all_vals = {
        "mean": mean,
        "std_err": std_err,
        "upper_ci": upper,
        "lower_ci": lower,
        "std": std,
        "median": median,
    }
    stats = p["stats"]
    if stats is None:
        return all_vals
    out = {}
    for s in stats:
        if s == "ci":
            out["upper_ci"] = upper
            out["lower_ci"] = lower
        elif s in all_vals:
            out[s] = all_vals[s]
    return out


def same(a, b):
    if set(a) != set(b):
        return False
    for k, x in a.items():
        y = b[k]
        if math.isnan(x) or math.isnan(y):
            if not (math.isnan(x) and math.isnan(y)):
                return False
        elif not math.isclose(x, y, rel_tol=1e-7, abs_tol=1e-9):
            return False
    return True
