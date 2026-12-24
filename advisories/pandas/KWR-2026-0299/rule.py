import random


def sample(rng: random.Random):
    scale = rng.choice([1.0, 1e-6, 1e-11, 1e-13, 1e-14, 1e-20])
    values = [rng.choice([1.0, 2.0, 3.0, 5.0, -4.0, 7.5]) * scale * rng.choice([1, 1, 10]) for _ in range(rng.randint(2, 6))]
    if rng.random() < 0.6:
        values.insert(rng.randrange(len(values) + 1), None)
    return {"dtype": rng.choice(["Float64", "Float32", "Float64", "float64"]),
            "method": rng.choice(["average", "min", "max", "dense", "first"]), "values": values}


def applies(p):
    if p["dtype"] == "float64" or p["method"] == "first" or None not in p["values"]:
        return False
    known = sorted(v for v in p["values"] if v is not None)
    return any(a != b and b - a <= 1.000001e-13 for a, b in zip(known, known[1:]))


def workaround(p):
    import pandas as pd

    r = pd.Series(p["values"], dtype=p["dtype"]).astype("float64").rank(method=p["method"])
    return [None if missing else float(v) for v, missing in zip(r.tolist(), r.isna().tolist())]
