import random


def sample(rng: random.Random):
    func = rng.choice(["var", "std", "stats", "moment", "mean", "var", "moment"])
    n = rng.choice([1, 2, 2, 3, 4, 5, 6])
    scalar = rng.random() < 0.12
    if scalar:
        n = 1
    # Several intervals: each reaches at least 2.5 standard deviations to both sides of 0. With narrower intervals the
    # repeated wrong variance is negative (the sum of the interval variances is below n - 1) and numpy warns, so those
    # results are not silent and are left out of the sample; the advisory says so. A single interval can be any width.
    if n == 1:
        a = [round(rng.uniform(-4, 1), 2)]
        b = [round(a[0] + rng.uniform(0.3, 5), 2)]
    elif rng.random() < 0.15:
        av = round(-rng.uniform(2.5, 6), 2)
        bv = round(rng.uniform(2.5, 6), 2)
        a = [av] * n
        b = [bv] * n
    else:
        a = [round(-rng.uniform(2.5, 6), 2) for _ in range(n)]
        b = [round(rng.uniform(2.5, 6), 2) for _ in range(n)]
    loc = rng.choice([0.0, 0.0, 1.5, -2.0, "array"])
    scale = rng.choice([1.0, 1.0, 2.0, 0.5, "array"])
    p = {"func": func, "a": a, "b": b, "loc": loc, "scale": scale, "container": rng.choice(["list", "list", "tuple", "ndarray"])}
    if n == 1 and scalar:
        p["a"], p["b"] = a[0], b[0]
        p["container"] = "list"
    if loc == "array":
        p["loc"] = [round(rng.uniform(-3, 3), 1) for _ in range(n)] if n > 1 or not scalar else 0.0
    if scale == "array":
        p["scale"] = [round(rng.uniform(0.3, 3), 1) for _ in range(n)] if n > 1 or not scalar else 1.0
    if func == "moment":
        # on affected releases moment() raises TypeError (not a silent value) for array loc or scale and for NumPy arrays
        p["loc"], p["scale"] = (rng.choice([0.0, 1.5, -2.0]) if isinstance(p["loc"], list) else p["loc"],
                                rng.choice([1.0, 2.0, 0.5]) if isinstance(p["scale"], list) else p["scale"])
        p["container"] = rng.choice(["list", "tuple"]) if isinstance(p["a"], list) else "list"
    if func == "stats":
        p["moments"] = rng.choice(["m", "v", "s", "k", "mv", "mvsk", "sk", "vs"])
    if func == "moment":
        p["n"] = rng.choice([1, 2, 3, 4])
    return p


def applies(p):
    # Both a and b must hold at least two values, and the call must ask for variance,
    # standard deviation, skewness, kurtosis, or a moment of order 2 or higher.
    if not (isinstance(p["a"], list) and len(p["a"]) >= 2 and isinstance(p["b"], list) and len(p["b"]) >= 2):
        return False
    f = p["func"]
    if f in ("var", "std"):
        return True
    if f == "moment":
        return p["n"] >= 2
    if f == "stats":
        return any(c in p["moments"] for c in "vsk")
    return False


def workaround(p):
    from scipy.stats import truncnorm

    # one scalar call per interval
    k = len(p["a"])
    pick = lambda x, i: x[i] if isinstance(x, list) else x        # noqa: E731
    rows = []
    for i in range(k):
        a, b, loc, scale = (float(pick(p[key], i)) for key in ("a", "b", "loc", "scale"))
        if p["func"] == "moment":
            rows.append(float(truncnorm.moment(p["n"], a, b, loc=loc, scale=scale)))
        elif p["func"] == "stats":
            r = truncnorm.stats(a, b, loc=loc, scale=scale, moments=p["moments"])
            rows.append([float(v) for v in (r if len(p["moments"]) > 1 else [r])])
        else:
            rows.append(float(getattr(truncnorm, p["func"])(a, b, loc=loc, scale=scale)))
    if p["func"] == "stats":
        return [[row[j] for row in rows] for j in range(len(p["moments"]))]
    return rows
