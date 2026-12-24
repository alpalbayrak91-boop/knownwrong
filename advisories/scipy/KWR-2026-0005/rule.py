import random


def sample(rng: random.Random):
    via = rng.choice(["direct", "direct", "cdist", "pdist"])
    n = rng.randint(1, 10)
    density = rng.choice([0.2, 0.5, 0.8])

    def row():
        return [1 if rng.random() < density else 0 for _ in range(n)]

    kind = rng.choice(["none", "uniform", "ints", "floats", "floats", "zeros"])
    if kind == "none":
        w = None
    elif kind == "uniform":
        w = [rng.choice([0.5, 1.0, 1.0, 2.0, 3.0])] * n
    elif kind == "ints":
        w = [rng.randint(1, 6) for _ in range(n)]
    elif kind == "floats":
        w = [round(rng.uniform(0.05, 5.0), 3) for _ in range(n)]
    else:
        w = [rng.choice([0.0, 0.0, 1.0, 2.5]) for _ in range(n)]
    dtype = rng.choice(["int", "bool", "float"])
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
    for a, b in pairs:                      # 0/0 raises on every release; not a silent wrong value
        total = sum(wi for x, y, wi in zip(a, b, weight) if (x and y) or (not x and not y)) + \
            sum(wi for x, y, wi in zip(a, b, weight) if bool(x) != bool(y))
        if total == 0:
            return sample(rng)
        if sum(wi for x, y, wi in zip(a, b, weight) if bool(x) != bool(y)) == 0 and \
                sum(wi for x, y, wi in zip(a, b, weight) if bool(x) == bool(y)) == 0:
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
    # weights given, and for some pair of vectors: matched positions carry weight, and the weight of the mismatched
    # positions is not simply their count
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

    u, v, w = np.asarray(u, bool), np.asarray(v, bool), np.asarray(w, float)
    ntt = (u * v * w).sum()
    nff = ((1 - u) * (1 - v) * w).sum()
    ntf = ((1 - u) * v * w).sum()
    nft = (u * (1 - v) * w).sum()
    return float(2 * (ntf + nft) / (ntt + nff + 2 * (ntf + nft)))


def workaround(p):
    if p["via"] == "direct":
        return _one(p["u"], p["v"], p["w"])
    if p["via"] == "cdist":
        return [[_one(a, b, p["w"]) for b in p["v"]] for a in p["u"]]
    rows = p["u"]
    return [_one(rows[i], rows[j], p["w"]) for i in range(len(rows)) for j in range(i + 1, len(rows))]
