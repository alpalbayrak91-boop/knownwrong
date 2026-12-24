import random


def sample(rng: random.Random):
    n = rng.randint(3, 6)
    g = [rng.choice([1, 2]) for _ in range(n)]
    dtype = rng.choice(["Float64", "Float32", "Int64", "Int32", "UInt64", "boolean", "float64"])
    has_na = rng.random() < 0.7
    if dtype == "boolean":
        pool = [True, False]
    elif dtype in ("Int64", "Int32", "UInt64"):
        pool = [0, 1, 2, 5, 10]
    else:
        pool = [1.0, 2.0, 3.5, 5.0]
    values = [rng.choice(pool) for _ in range(n)]
    if has_na:
        values[rng.randrange(n)] = None
        if rng.random() < 0.35:
            values[rng.randrange(n)] = None
    return {
        "target": rng.choice(["series", "frame"]),
        "g": g,
        "values": values,
        "dtype": dtype,
        "method": rng.choice(["average", "min", "max", "first", "dense"]),
        "na_option": rng.choice(["top", "bottom", "keep"]),
        "ascending": rng.choice([True, False]),
        "pct": rng.choice([True, False]),
    }


def applies(p):
    if p["dtype"] == "float64":
        return False
    if p["na_option"] not in ("top", "bottom"):
        return False
    return None in p["values"]


def workaround(p):
    import pandas as pd

    s = pd.Series(p["values"], dtype=p["dtype"]).astype("float64")
    df = pd.DataFrame({"g": p["g"], "x": s})
    gb = df.groupby("g")
    target = gb["x"] if p.get("target", "series") == "series" else gb
    res = target.rank(
        method=p.get("method", "average"),
        na_option=p["na_option"],
        ascending=p.get("ascending", True),
        pct=p.get("pct", False),
    )
    vals = res["x"].tolist() if p.get("target", "series") == "frame" else res.tolist()
    return ["NA" if pd.isna(v) else float(v) for v in vals]
