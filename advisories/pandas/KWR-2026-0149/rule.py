import math
import random


def sample(rng: random.Random):
    kind = rng.choice(["rolling", "expanding"])
    method = rng.choice(["skew", "kurt"])
    container = rng.choice(["Series", "DataFrame"])
    dtype = rng.choice(["float64", "float32", "Float64"])
    # Pick scales spanning well below, near, and well above pop_var = 1e-14 (std ~ 1e-7)
    scale = rng.choice([1e-10, 1e-8, 3e-8, 5e-8, 1e-7, 1e-6, 1e-3, 1.0])
    length = rng.randint(4, 9)
    values = [round(rng.uniform(-4.0, 4.0), 3) * scale for _ in range(length)]
    # Ensure distinct values so windows do not hit KWR-2026-0181 (constant windows).
    while len(set(values)) < length:
        values = [round(rng.uniform(-4.0, 4.0), 3) * scale for _ in range(length)]
    if rng.random() < 0.35:
        values[rng.randrange(length)] = None
    if kind == "expanding":
        window = None
        min_periods = rng.randint(1, 5)
    else:
        window = rng.randint(3, min(6, length))
        min_periods = rng.randint(1, window)
    return {
        "values": values,
        "kind": kind,
        "window": window,
        "min_periods": min_periods,
        "method": method,
        "dtype": dtype,
        "container": container,
    }


def applies(p):
    values = p["values"]
    w = p["window"]
    mp = p["min_periods"]
    min_req = 3 if p["method"] == "skew" else 4
    for i in range(len(values)):
        start = 0 if p["kind"] == "expanding" else max(0, i + 1 - w)
        win = [x for x in values[start:i + 1] if x is not None]
        n = len(win)
        if n < mp or n < min_req or min(win) == max(win):
            continue
        mean = math.fsum(win) / n
        m2 = math.fsum((x - mean) ** 2 for x in win)
        if m2 <= n * 1e-14:
            return True
    return False


def workaround(p):
    import pandas as pd

    scale = 1e8
    scaled = [None if x is None else x * scale for x in p["values"]]
    obj = pd.DataFrame({"a": scaled}, dtype="float64") if p["container"] == "DataFrame" else pd.Series(scaled, dtype="float64")
    win = obj.expanding(min_periods=p["min_periods"]) if p["kind"] == "expanding" else obj.rolling(window=p["window"], min_periods=p["min_periods"])
    res = getattr(win, p["method"])()
    if p["container"] == "DataFrame":
        res = res["a"]
    return [float(value) for value in res.tolist()]
