import random


def sample(rng: random.Random):
    dtype = rng.choice(["int64", "int32", "float64", "Int64", "Float64", "object"])
    check = rng.choice(["is_unique", "is_monotonic_increasing", "is_monotonic_decreasing"])
    if rng.random() < 0.65:
        prime = check if check == "is_unique" else rng.choice(["is_monotonic_increasing", "is_monotonic_decreasing"])
    else:
        prime = rng.choice([None, "is_unique", "is_monotonic_increasing", "is_monotonic_decreasing"])
    do_copy = rng.random() < 0.4
    pattern = rng.choice(["inc_dup", "dec_dup", "nonmono_dup", "unique_inc", "const", "single"])
    n = 1 if pattern == "single" else rng.randint(2, 6)
    if pattern == "inc_dup":
        vals = sorted([rng.randint(1, 3) for _ in range(n)])
    elif pattern == "dec_dup":
        vals = sorted([rng.randint(1, 3) for _ in range(n)], reverse=True)
    elif pattern == "nonmono_dup":
        vals = [rng.randint(1, 3) for _ in range(n)]
    elif pattern == "unique_inc":
        vals = list(range(1, n + 1))
    else:
        v = rng.randint(1, 3)
        vals = [v] * n

    if dtype in ("float64", "Float64"):
        vals = [float(v) for v in vals]
    elif dtype == "object":
        vals = [f"k{v}" for v in vals]

    step = rng.choice([1, 1, 2, -1])
    if step > 0:
        start = rng.choice([None, 0, 1, 2, n - 1, n])
        stop = rng.choice([None, 1, 2, 3, n])
    else:
        start = rng.choice([None, n - 1, max(0, n - 2)])
        stop = rng.choice([None, 0, 1, 2])

    return {
        "values": vals,
        "dtype": dtype,
        "start": start,
        "stop": stop,
        "step": step,
        "prime": prime,
        "check": check,
        "do_copy": do_copy,
    }


def applies(p):
    prime = p["prime"]
    check = p["check"]
    vals = p["values"]
    sub = vals[slice(p["start"], p["stop"], p["step"])]

    if check == "is_unique":
        if prime != "is_unique":
            return False
        parent_unique = len(vals) == len(set(vals))
        sub_unique = len(sub) == len(set(sub))
        return (not parent_unique) and sub_unique

    if prime not in ("is_monotonic_increasing", "is_monotonic_decreasing"):
        return False
    parent_inc = all(vals[i] <= vals[i + 1] for i in range(len(vals) - 1))
    parent_dec = all(vals[i] >= vals[i + 1] for i in range(len(vals) - 1))
    if not (parent_inc ^ parent_dec):
        return False
    if len(set(sub)) > 1:
        return False
    rev = p["step"] < 0
    eff_inc = parent_dec if rev else parent_inc
    eff_dec = parent_inc if rev else parent_dec
    if check == "is_monotonic_increasing":
        return not eff_inc
    return not eff_dec


def workaround(p):
    import pandas as pd

    idx = pd.Index(p["values"], dtype=p["dtype"])
    if p["prime"]:
        bool(getattr(idx, p["prime"]))
    sub = idx[slice(p["start"], p["stop"], p["step"])]
    if p["do_copy"]:
        sub = sub.copy()
    fresh = pd.Index(sub.tolist(), dtype=p["dtype"])
    return bool(getattr(fresh, p["check"]))
