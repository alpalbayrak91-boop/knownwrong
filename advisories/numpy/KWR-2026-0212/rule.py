import random


def sample(rng: random.Random):
    fn = rng.choice(["quantile", "percentile"])
    rows = rng.choice([2, 3])
    cols = rng.choice([2, 3])
    a = [[float(rng.randint(0, 10)) for _ in range(cols)] for _ in range(rows)]
    if rng.random() < 0.25:
        w = [[1.0] * cols for _ in range(rows)]
    else:
        w = [[rng.choice([1.0, 2.0, 5.0, 10.0, 100.0]) for _ in range(cols)] for _ in range(rows)]
    q0 = rng.choice([0.2, 0.4, 0.5, 0.6, 0.8])
    q = q0 * 100.0 if fn == "percentile" else q0
    axis = rng.choice([(0, 1), (1, 0), None, 0, 1])
    return {"fn": fn, "a": a, "w": w, "q": q, "axis": axis}


def applies(p):
    if not isinstance(p["axis"], tuple) or len(p["axis"]) < 2:
        return False
    flat_w = [x for row in p["w"] for x in row]
    flat_a = [x for row in p["a"] for x in row]
    return len(set(flat_w)) > 1 and len(set(flat_a)) > 1


def workaround(p):
    import numpy as np

    a = np.asarray(p["a"], dtype=float)
    w = np.asarray(p["w"], dtype=float)
    fn = getattr(np, p["fn"])
    if isinstance(p["axis"], tuple):
        res = fn(a.ravel(), p["q"], axis=None, weights=w.ravel(), method="inverted_cdf")
    else:
        res = fn(a, p["q"], axis=p["axis"], weights=w, method="inverted_cdf")
    return float(np.asarray(res).ravel()[0])
