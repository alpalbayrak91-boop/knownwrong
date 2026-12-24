import random


def sample(rng: random.Random):
    n = rng.randint(2, 8)
    val_kind = rng.choice(["distinct", "distinct", "repeated", "constant"])
    if val_kind == "constant":
        c = float(rng.randint(-10, 10))
        vals = [c] * n
    elif val_kind == "repeated":
        vals = [float(rng.choice([1, 2, 3, 4])) for _ in range(n)]
    else:
        vals = [float(rng.randint(-20, 40) + i * 0.25) for i in range(n)]
    ng = rng.choice([1, 2, 3])
    group = [rng.randrange(ng) for _ in range(n)]
    kind_idx = rng.choice(["inc", "dup_inc", "all_same", "rev", "shuf", "dup_dec"])
    if kind_idx == "inc":
        index = sorted(rng.sample(range(-10, 30), n))
    elif kind_idx == "dup_inc":
        index = sorted(rng.choices(range(max(1, n // 2)), k=n))
    elif kind_idx == "all_same":
        index = [rng.choice([0, 2])] * n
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


def _group_order(group, sort):
    n = len(group)
    if sort:
        keys = sorted(set(group))
    else:
        keys = list(dict.fromkeys(group))
    order = []
    for k in keys:
        order.extend(i for i in range(n) if group[i] == k)
    return order


def applies(p):
    if p["engine"] != "numba" or p["func"] == "sum":
        return False
    vals = p["vals"]
    if len(set(vals)) <= 1:
        return False
    idx = p["index"]
    if any(a > b for a, b in zip(idx, idx[1:])):
        return True
    # Non-decreasing index with duplicates: grouping must reorder rows for unstable argsort to misplace ties.
    order = _group_order(p["group"], p.get("sort", True))
    return len(set(idx)) < len(idx) and order != list(range(len(idx)))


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
