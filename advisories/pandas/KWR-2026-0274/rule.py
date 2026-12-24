import random


def sample(rng: random.Random):
    api = rng.choice(["series", "dataframe", "groupby"])
    kind = rng.choice(["digit_obj", "signed_or_dec_obj", "int_obj", "float64"])
    if kind == "digit_obj":
        dtype = "object"
        n = rng.randint(2, 4)
        first = str(rng.choice([1, 2, 5, 10, 25]))
        rest = [str(rng.choice([0, 1, 2, 5, 10, 25])) for _ in range(n - 1)]
        values = [first] + rest
    elif kind == "signed_or_dec_obj":
        dtype = "object"
        n = rng.randint(2, 4)
        first = rng.choice(["-1", "-5", "1", "2", "1.5"])
        if "." in first:
            rest = [rng.choice(["0", "1", "2", "5"]) for _ in range(n - 1)]
        else:
            rest = [rng.choice(["0", "1", "2", "5"]) for _ in range(n - 1)]
            if rng.random() < 0.5:
                idx = rng.randrange(len(rest))
                rest[idx] = rng.choice(["2.5", "0.5"])
        values = [first] + rest
    elif kind == "int_obj":
        dtype = "object"
        n = rng.randint(1, 4)
        values = [rng.choice([0, 1, 2, 5, 10, 25]) for _ in range(n)]
    else:
        dtype = "float64"
        n = rng.randint(1, 4)
        values = [str(rng.choice([1, 2, 5, 10, 25])) for _ in range(n)]
    return {"api": api, "values": values, "dtype": dtype}


def _is_float(s):
    try:
        float(s)
        return True
    except ValueError:
        return False


def applies(p):
    if p["dtype"] != "object":
        return False
    vals = p["values"]
    if len(vals) < 2 or not all(isinstance(v, str) for v in vals):
        return False
    if not _is_float("".join(vals)):
        return False
    return any(float(v) != 0.0 for v in vals[:-1])


def workaround(p):
    import pandas as pd
    api = p.get("api", "series")
    s = pd.Series(p["values"], dtype=p["dtype"]).astype(float)
    if api == "series":
        return float(s.mean())
    if api == "dataframe":
        return float(pd.DataFrame({"a": s}).mean().iloc[0])
    if api == "groupby":
        df = pd.DataFrame({"g": [0] * len(s), "a": s})
        return float(df.groupby("g")["a"].mean().iloc[0])
    raise ValueError(api)
