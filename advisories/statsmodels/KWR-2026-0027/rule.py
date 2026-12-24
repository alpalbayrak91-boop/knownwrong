import random


def _pm_root(y, v):
    k = len(y)

    def q(tau2):
        w = [1.0 / (vi + tau2) for vi in v]
        ybar = sum(wi * yi for wi, yi in zip(w, y)) / sum(w)
        return sum(wi * (yi - ybar) ** 2 for wi, yi in zip(w, y))

    target = k - 1
    if q(0.0) <= target:
        return 0.0
    lo, hi = 0.0, 1.0
    while q(hi) > target:
        hi *= 2.0
    for _ in range(120):
        mid = 0.5 * (lo + hi)
        if q(mid) > target:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def sample(rng: random.Random):
    method = rng.choice(["pm", "iterated", None, "pm", "iterated", "dl"])
    k = rng.randint(3, 6)
    if rng.random() < 0.15:
        base = rng.uniform(-1.0, 1.0)
        eff = [round(base + rng.uniform(-0.02, 0.02), 4) for _ in range(k)]
        var = [round(rng.uniform(0.1, 0.5), 4) for _ in range(k)]
    else:
        eff = [round(rng.uniform(-2.0, 2.0), 4) for _ in range(k)]
        # Keep study variances within a balanced range so iteration from below does not overshoot.
        v0 = round(rng.uniform(0.05, 0.2), 4)
        var = [v0] * k if rng.random() < 0.5 else [round(v0 * rng.uniform(0.7, 1.3), 4) for _ in range(k)]
    root = _pm_root(eff, var)
    mode = rng.choice(["zero", "below", "slightly_above", "above", "far_above"])
    if mode == "zero":
        start = 0.0
    elif mode == "below":
        start = root * rng.uniform(0.1, 0.9) if root > 0 else 0.0
    elif mode == "slightly_above":
        start = root + rng.choice([1e-5, 1e-3, 0.02])
    elif mode == "above":
        start = root + rng.uniform(0.1, 2.0)
    else:
        start = root + rng.uniform(2.0, 10.0)
    return {"effect": eff, "variance": var, "method_re": method, "start": round(start, 8)}


def applies(p):
    method = p["method_re"] or "iterated"
    if method not in ("pm", "iterated"):
        return False
    y, v = p["effect"], p["variance"]
    k = len(y)
    w0 = [1.0 / vi for vi in v]
    ybar0 = sum(wi * yi for wi, yi in zip(w0, y)) / sum(w0)
    q0 = sum(wi * (yi - ybar0) ** 2 for wi, yi in zip(w0, y))
    if q0 <= k - 1:
        return False
    root = _pm_root(y, v)
    return p["start"] > root


def workaround(p):
    import numpy as np
    from scipy.optimize import brentq

    eff = np.asarray(p["effect"], dtype=float)
    var = np.asarray(p["variance"], dtype=float)
    k = len(eff)

    def ee(tau2):
        w = 1.0 / (var + tau2)
        m = w.dot(eff) / w.sum()
        return float(w.dot((eff - m) ** 2) - (k - 1))

    if ee(0.0) <= 0.0:
        return 0.0
    hi = 1.0
    while ee(hi) > 0.0:
        hi *= 2.0
    return float(brentq(ee, 0.0, hi, xtol=1e-12, rtol=1e-12))
