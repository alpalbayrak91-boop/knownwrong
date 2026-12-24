import random


def sample(rng: random.Random):
    n_groups = rng.choice([1, 2, 2, 3])
    n_rows = rng.randint(4, 8)
    group_names = ["g" + str(i) for i in range(n_groups)]
    mode = rng.choice(["interleaved", "interleaved", "sorted", "contiguous_unsorted"])
    if mode == "sorted":
        a = sorted(rng.choice(group_names) for _ in range(n_rows))
    elif mode == "contiguous_unsorted" and n_groups >= 2:
        order = group_names[:]
        rng.shuffle(order)
        if order == sorted(order):
            order = list(reversed(order))
        counts = [rng.randint(1, 3) for _ in order]
        a = [g for g, c in zip(order, counts) for _ in range(c)]
        n_rows = len(a)
    else:
        a = [rng.choice(group_names) for _ in range(n_rows)]
    xs = [float(rng.randint(-10, 20)) for _ in range(n_rows)]
    ys = [float(rng.randint(-10, 20)) for _ in range(n_rows)]
    return {
        "df": {"a": a, "x": xs, "y": ys},
        "window": rng.choice([2, 3, 4]),
        "method": rng.choice(["corr", "cov"]),
        "sort": rng.choice([True, False]),
        "select": rng.choice([True, False]),
    }


def _is_interleaved(keys):
    seen = set()
    prev = None
    for k in keys:
        if k != prev:
            if k in seen:
                return True
            seen.add(k)
            prev = k
    return False


def applies(p):
    keys = p["df"]["a"]
    if p.get("sort", True):
        return keys != sorted(keys)
    return _is_interleaved(keys)


def workaround(p):
    import pandas as pd

    df = pd.DataFrame(p["df"])
    df_sorted = df.sort_values("a", kind="mergesort")
    g = df_sorted.groupby("a", sort=p.get("sort", True))
    if p.get("select", True):
        g = g[["x", "y"]]
    result = getattr(g.rolling(p["window"], min_periods=2), p["method"])()
    corr = result.xs("y", level=-1)["x"].droplevel(0)
    return [None if v != v else float(v) for v in corr.reindex(df.index)]
