import math
import random


def sample(rng: random.Random):
    api = rng.choice(["series", "dataframe", "groupby"])
    kind = rng.choice([
        "digit_obj",
        "signed_or_dec_obj",
        "zero_prefix_wrong_obj",
        "coincidence_obj",
        "int_obj",
        "float_obj",
        "float64",
    ])
    if kind == "digit_obj":
        dtype = "object"
        values = [str(rng.randint(1, 99)) for _ in range(rng.randint(2, 5))]
    elif kind == "signed_or_dec_obj":
        dtype = "object"
        first = rng.choice(["-1", "-25", "+3", "1.5", "-0.25", "1e2"])
        rest = [str(rng.randint(1, 9)) for _ in range(rng.randint(1, 3))]
        values = [first] + rest
    elif kind == "zero_prefix_wrong_obj":
        dtype = "object"
        z = rng.choice(["0.0", "0.00", "-0", "0e0"])
        values = [z, str(rng.randint(1, 9))]
    elif kind == "coincidence_obj":
        dtype = "object"
        if rng.random() < 0.5:
            values = ["0"] * rng.randint(1, 2) + [str(rng.randint(1, 50))]
        else:
            values = [rng.choice(["0.5", "1.5", "3.25", "2."])] + ["0"] * rng.randint(1, 2)
    elif kind == "int_obj":
        dtype = "object"
        values = [rng.choice([-3, 0, 1, 2, 5, 10, 25]) for _ in range(rng.randint(1, 5))]
    elif kind == "float_obj":
        dtype = "object"
        values = [rng.choice([-1.5, 0.0, 1.25, 2.5, 10.75]) for _ in range(rng.randint(1, 5))]
    else:
        dtype = "float64"
        values = [str(rng.choice([-2, 0, 1, 3.5, 10, 25])) for _ in range(rng.randint(1, 5))]
    return {"api": api, "values": values, "dtype": dtype}


def _is_finite_float(s: str) -> bool:
    try:
        return math.isfinite(float(s))
    except ValueError:
        return False


def _is_parsable_float(s: str) -> bool:
    try:
        float(s)
        return True
    except ValueError:
        return False


def applies(p):
    if p["dtype"] != "object":
        return False
    vals = p["values"]
    if len(vals) < 2 or not all(isinstance(v, str) and _is_finite_float(v) for v in vals):
        return False
    return _is_parsable_float("".join(vals))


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
