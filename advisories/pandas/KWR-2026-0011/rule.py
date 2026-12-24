import math
import random


def sample(rng: random.Random):
    method = rng.choice(["std", "var"])
    container = rng.choice(["Series", "DataFrame"])
    dtype = rng.choice(["float64", "Float64"])
    ddof = rng.choice([0, 1])
    window = rng.randint(2, 4)
    min_periods = rng.randint(max(1, ddof + 1), window)
    n_after = window + rng.randint(0, 2)
    base = rng.choice([0.0, 10.0, 1000.0])
    # Draw small varying tail values
    tail = [base + float(rng.randint(0, 5)) for _ in range(n_after)]
    if rng.random() < 0.25 and len(tail) > min_periods:
        tail[rng.randrange(len(tail) - 1)] = None
    # Either prepend no outlier (normal scale), or an outlier clearly above 1e8,
    # keeping away from the fuzzy 1e5..1e7 boundary where cancellation may be tiny.
    outlier_mag = rng.choice([None, None, 10.0, 100.0, 1e9, 1e12, 1e17, -1e17])
    if outlier_mag is None:
        values = tail
    else:
        n_lead = rng.randint(1, 2)
        lead = [outlier_mag * rng.choice([1.0, 1.5]) for _ in range(n_lead)]
        values = lead + tail
    return {
        "values": values,
        "window": window,
        "min_periods": min_periods,
        "method": method,
        "ddof": ddof,
        "dtype": dtype,
        "container": container,
    }


def applies(p):
    vals, w, mp, ddof = p["values"], p["window"], p["min_periods"], p["ddof"]
    if len(vals) <= w:
        return False
    for i in range(w, len(vals)):
        start = i + 1 - w
        win = [x for x in vals[start:i + 1] if x is not None]
        n = len(win)
        if n < mp or n <= ddof or min(win) == max(win):
            continue
        mean = math.fsum(win) / n
        s = math.sqrt(math.fsum((x - mean) ** 2 for x in win) / n)
        if s == 0.0:
            continue
        removed = [x for x in vals[:start] if x is not None]
        if removed and max(abs(x - mean) for x in removed) >= 1e7 * s:
            return True
    return False


def workaround(p):
    import pandas as pd

    ddof = p["ddof"]
    method = p["method"]
    def fn(x):
        x = x[x == x]
        n = len(x)
        if n <= ddof:
            return float("nan")
        m = x.mean()
        var = ((x - m) ** 2).sum() / (n - ddof)
        if method == "var":
            return var
        if method == "std":
            return var ** 0.5
        return (var / n) ** 0.5

    obj = pd.DataFrame({"a": p["values"]}, dtype=p["dtype"]) if p["container"] == "DataFrame" else pd.Series(p["values"], dtype=p["dtype"])
    out = obj.rolling(p["window"], min_periods=p["min_periods"]).apply(fn, raw=True)
    if p["container"] == "DataFrame":
        out = out["a"]
    return [None if v != v else float(v) for v in out.tolist()]
