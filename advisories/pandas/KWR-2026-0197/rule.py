import random

MASKED_DTYPES = frozenset({
    "Float32", "Float64",
    "Int8", "Int16", "Int32", "Int64",
    "UInt8", "UInt16", "UInt32", "UInt64",
    "boolean",
})


def sample(rng: random.Random):
    n = rng.randint(1, 8)
    g = [rng.randint(1, rng.choice([1, 2, 3])) for _ in range(n)]
    dtype = rng.choice([
        "Float64", "Float32", "Int8", "Int16", "Int32", "Int64",
        "UInt8", "UInt16", "UInt32", "UInt64", "boolean", "float64", "float32",
    ])
    na_mode = rng.choice(["some", "some", "none", "all"])
    if dtype == "boolean":
        pool = [True, False]
    elif dtype.startswith("UInt"):
        pool = [0, 1, 2, 5, 10, 20]
    elif dtype.startswith("Int"):
        pool = [-10, -2, 0, 1, 2, 5, 10]
    else:
        pool = [-3.5, -1.0, 0.0, 1.0, 2.0, 3.5, 5.0]
    if na_mode == "all":
        values = [None] * n
    else:
        values = [rng.choice(pool) for _ in range(n)]
        if na_mode == "some":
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
    if p["dtype"] not in MASKED_DTYPES:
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
