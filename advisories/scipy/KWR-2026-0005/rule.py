import random


def sample(rng: random.Random):
    via = rng.choice(["direct", "direct", "cdist", "pdist"])
    n = rng.randint(1, 10)
    density = rng.choice([0.2, 0.5, 0.8])
    dtype = rng.choice(["int", "bool", "float"])

    def row():
        if via != "direct" and dtype in ("int", "float") and rng.random() < 0.2:
            return [rng.choice([0, 1, 2]) for _ in range(n)]
        return [1 if rng.random() < density else 0 for _ in range(n)]

    kind = rng.choice(["none", "uniform", "ints", "floats", "zeros", "cancel_to_count"])
    if kind == "none":
        w = None
    elif kind == "uniform":
        w = [rng.choice([0.5, 1.0, 1.0, 2.0, 3.0])] * n
    elif kind == "ints":
        w = [rng.randint(1, 6) for _ in range(n)]
    elif kind == "cancel_to_count" and n >= 3:
        w = [1.0] * n
        i, j = rng.sample(range(n), 2)
        alpha = rng.choice([0.25, 0.4, 0.6, 0.75])
        w[i] = alpha
        w[j] = 2.0 - alpha
    elif kind == "floats":
        w = [round(rng.uniform(0.05, 5.0), 3) for _ in range(n)]
    else:
        w = [rng.choice([0.0, 0.0, 1.0, 2.5]) for _ in range(n)]

    if via == "direct":
        u, v = row(), row()
        if rng.random() < 0.15:
            v = list(u)
        pairs = [(u, v)]
    elif via == "cdist":
        u, v = [row() for _ in range(rng.randint(1, 3))], [row() for _ in range(rng.randint(1, 3))]
        pairs = [(a, b) for a in u for b in v]
    else:
        u, v = [row() for _ in range(rng.randint(2, 4))], None
        pairs = [(u[i], u[j]) for i in range(len(u)) for j in range(i + 1, len(u))]

    weight = w if w is not None else [1.0] * n
    # Exclude all-zero total weight pairs here because SciPy 1.7.0 raises ZeroDivisionError
    # (whereas affected releases return 1.0 when a mismatch exists; documented in limits).
    for a, b in pairs:
        if sum(wi for wi in weight) == 0:
            return sample(rng)
    return {"via": via, "dtype": dtype, "u": u, "v": v, "w": w}


def _pairs(p):
    if p["via"] == "direct":
        return [(p["u"], p["v"])]
    if p["via"] == "cdist":
        return [(a, b) for a in p["u"] for b in p["v"]]
    rows = p["u"]
    return [(rows[i], rows[j]) for i in range(len(rows)) for j in range(i + 1, len(rows))]


def applies(p):
    if p["w"] is None:
        return False
    for a, b in _pairs(p):
        matched = sum(w for x, y, w in zip(a, b, p["w"]) if bool(x) == bool(y))
        mismatched = sum(w for x, y, w in zip(a, b, p["w"]) if bool(x) != bool(y))
        count = sum(1 for x, y in zip(a, b) if bool(x) != bool(y))
        if matched > 0 and abs(mismatched - count) > 1e-12:
            return True
    return False


def _one(u, v, w):
    import numpy as np

    u_b, v_b = np.asarray(u, dtype=bool), np.asarray(v, dtype=bool)
    w_f = np.ones(u_b.shape, dtype=float) if w is None else np.asarray(w, dtype=float)
    match_sum = ((u_b == v_b) * w_f).sum()
    mismatch_sum = ((u_b != v_b) * w_f).sum()
    return float(2.0 * mismatch_sum / (match_sum + 2.0 * mismatch_sum))


def workaround(p):
    if p["via"] == "direct":
        return _one(p["u"], p["v"], p["w"])
    if p["via"] == "cdist":
        return [[_one(a, b, p["w"]) for b in p["v"]] for a in p["u"]]
    rows = p["u"]
    return [_one(rows[i], rows[j], p["w"]) for i in range(len(rows)) for j in range(i + 1, len(rows))]
