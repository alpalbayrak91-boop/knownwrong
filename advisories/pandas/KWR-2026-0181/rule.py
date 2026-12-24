import random


def sample(rng: random.Random):
    kind = rng.choice(["rolling", "expanding"])
    stat = rng.choice(["skew", "kurt"])
    container = rng.choice(["Series", "DataFrame"])
    dtype = rng.choice(["float64", "float32", "Float64", "int64"])
    length = rng.randint(3, 8)
    base = float(rng.choice([-42, -7, 0, 1, 5, 42, 100]))
    if dtype == "int64":
        base = int(base)
    mode = rng.choice(["constant", "constant_then_change", "change_then_constant", "varying"])
    if mode == "constant":
        values = [base] * length
    elif mode == "constant_then_change":
        values = [base] * length
        values[-1] = base + rng.choice([1, 2, -3, 5])
    elif mode == "change_then_constant":
        values = [base] * length
        values[0] = base + rng.choice([1, 2, -3, 5])
    else:
        # Spread values well above the KWR-2026-0149 pop_var <= 1e-14 cutoff.
        values = [base + rng.randint(0, 10) for _ in range(length)]
    if dtype != "int64" and rng.random() < 0.3:
        values[rng.randrange(length)] = None
    if kind == "expanding":
        window = None
        min_periods = rng.randint(1, min(5, length))
    else:
        window = rng.randint(2, min(6, length))
        min_periods = rng.randint(1, window)
    return {
        "values": values,
        "kind": kind,
        "window": window,
        "min_periods": min_periods,
        "stat": stat,
        "dtype": dtype,
        "container": container,
    }


def applies(p):
    values = p["values"]
    w = p["window"]
    mp = p["min_periods"]
    min_req = 3 if p["stat"] == "skew" else 4
    for i in range(len(values)):
        start = 0 if p["kind"] == "expanding" else max(0, i + 1 - w)
        xs = [x for x in values[start:i + 1] if x is not None]
        if len(xs) >= mp and len(xs) >= min_req and min(xs) == max(xs):
            return True
    return False


def workaround(p):
    import pandas as pd

    obj = pd.DataFrame({"a": p["values"]}, dtype=p["dtype"]) if p["container"] == "DataFrame" else pd.Series(p["values"], dtype=p["dtype"])
    win = obj.expanding(min_periods=p["min_periods"]) if p["kind"] == "expanding" else obj.rolling(p["window"], min_periods=p["min_periods"])
    res = getattr(win, p["stat"])()
    is_const = win.min() == win.max()
    res = res.mask(is_const)
    if p["container"] == "DataFrame":
        res = res["a"]
    return [None if v != v else float(v) for v in res.tolist()]
