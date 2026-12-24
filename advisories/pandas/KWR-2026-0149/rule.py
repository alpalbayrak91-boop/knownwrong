import math
import random


def sample(rng: random.Random):
    kind = rng.choice(["rolling", "expanding"])
    method = rng.choice(["skew", "kurt"])
    container = rng.choice(["Series", "DataFrame"])
    dtype = rng.choice(["float64", "float32", "Float64"])
    # Pick scales spanning far below (1e-16), near (1e-7), and well above pop_var = 1e-14.
    scale = rng.choice([1e-16, 1e-12, 1e-10, 1e-8, 3e-8, 5e-8, 1e-7, 1e-6, 1e-3, 1.0])
    offset = 0.0
    if dtype != "float32" and scale >= 1e-8 and rng.random() < 0.25:
        offset = rng.choice([1.0, -5.0])
    length = rng.randint(4, 9)
    values = [offset + round(rng.uniform(-4.0, 4.0), 3) * scale for _ in range(length)]
    # Ensure distinct values so windows do not hit constant-window behavior.
    while len(set(values)) < length:
        values = [offset + round(rng.uniform(-4.0, 4.0), 3) * scale for _ in range(length)]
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

    vals = p["values"]
    clean = [x for x in vals if x is not None]
    if len(clean) >= 2:
        mean = math.fsum(clean) / len(clean)
        max_dev = max(abs(x - mean) for x in clean)
        if max_dev > 0.0:
            scaled = [None if x is None else (x - mean) / max_dev for x in vals]
        else:
            scaled = vals
    else:
        scaled = vals
    obj = pd.DataFrame({"a": scaled}, dtype="float64") if p["container"] == "DataFrame" else pd.Series(scaled, dtype="float64")
    win = obj.expanding(min_periods=p["min_periods"]) if p["kind"] == "expanding" else obj.rolling(window=p["window"], min_periods=p["min_periods"])
    res = getattr(win, p["method"])()
    if p["container"] == "DataFrame":
        res = res["a"]
    return [float(value) for value in res.tolist()]
