import random


def sample(rng: random.Random):
    n = rng.randint(3, 6)
    vals = [float(rng.randint(1, 50) + i * 0.25) for i in range(n)]
    group = [rng.choice([0, 1, 2]) for _ in range(n)]
    kind_idx = rng.choice(["inc", "inc", "rev", "shuf", "dup_dec"])
    if kind_idx == "inc":
        index = sorted(rng.sample(range(-10, 30), n))
    elif kind_idx == "rev":
        index = sorted(rng.sample(range(-10, 30), n), reverse=True)
    elif kind_idx == "shuf":
        index = rng.sample(range(-10, 30), n)
    else:
        index = sorted(rng.choices([0, 1, 2], k=n), reverse=True)
    return {
        "target": rng.choice(["series", "frame"]),
        "func": rng.choice(["udf_id", "udf_double", "sum"]),
        "vals": vals,
        "group": group,
        "index": index,
        "engine": rng.choice(["numba", "numba", "cython"]),
        "sort": rng.choice([True, False]),
    }


def applies(p):
    if p["engine"] != "numba" or p["func"] == "sum":
        return False
    if len(set(p["vals"])) <= 1:
        return False
    idx = p["index"]
    return any(a >= b for a, b in zip(idx, idx[1:]))


def workaround(p):
    import pandas as pd

    df = pd.DataFrame({"vals": p["vals"], "group": p["group"]}, index=p["index"])
    gb = df.groupby("group", sort=p.get("sort", True))
    target = gb["vals"] if p.get("target", "series") == "series" else gb
    fn = p.get("func", "udf_id")
    if fn == "sum":
        res = target.transform("sum")
    elif fn == "udf_id":
        res = target.transform(lambda s: s)
    else:
        res = target.transform(lambda s: s * 2.0)
    if isinstance(res, pd.DataFrame):
        return [float(v) for v in res["vals"].to_numpy()]
    return [float(v) for v in res.to_numpy()]
