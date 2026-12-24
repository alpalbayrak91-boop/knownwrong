import random


def sample(rng: random.Random):
    diag = rng.random() < 0.2
    n = rng.randint(2, 6)
    dtype = rng.choice(["float64", "float32", "int64", "Float64", "Int64"])
    with_ties = rng.random() < 0.5
    if with_ties:
        pool = list(range(rng.randint(1, max(1, n - 1))))
        x = [float(rng.choice(pool)) for _ in range(n)]
        y = [float(rng.choice(pool)) for _ in range(n)]
    else:
        x = [float(i) for i in range(n)]
        y = [float(i) for i in range(n)]
        rng.shuffle(x)
        rng.shuffle(y)
    if dtype in ("float64", "float32", "Float64", "Int64") and n >= 3 and rng.random() < 0.25:
        x[rng.randrange(n)] = None
    if dtype == "int64":
        x = [int(v) for v in x]
    if diag:
        valid_x = sum(1 for v in x if v is not None)
        min_p = rng.choice([1, max(1, valid_x - 1), valid_x])
    else:
        min_p = rng.choice([1, 2])
    return {"x": x, "y": y, "dtype": dtype, "min_periods": min_p, "diag": diag}


def applies(p):
    if p.get("diag"):
        valid = sum(1 for v in p["x"] if v is not None)
        return valid == p["min_periods"]
    pairs = [(a, b) for a, b in zip(p["x"], p["y"]) if a is not None and b is not None]
    if len(pairs) < max(2, p["min_periods"]):
        return False
    x = [a for a, _ in pairs]
    y = [b for _, b in pairs]
    return len(set(x)) < len(x) or len(set(y)) < len(y)


def workaround(p):
    import pandas as pd
    from scipy.stats import kendalltau

    if p.get("diag"):
        valid = sum(1 for v in p["x"] if v is not None)
        return 1.0 if valid >= p["min_periods"] and valid >= 1 else None
    df = pd.DataFrame({"x": p["x"], "y": p["y"]}, dtype=p["dtype"]).dropna()
    if len(df) < max(2, p["min_periods"]):
        return None
    tau = kendalltau(df["x"].astype("float64"), df["y"].astype("float64")).correlation
    return None if pd.isna(tau) else float(tau)
