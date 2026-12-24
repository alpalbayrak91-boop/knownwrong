"""Rule for KWR-2026-0252: scipy.stats.pearsonr one-sided p-value when r < 0."""
import math


def _sample_r(x, y):
    n = len(x)
    mx = sum(x) / n
    my = sum(y) / n
    sxy = sum((a - mx) * (b - my) for a, b in zip(x, y))
    sxx = sum((a - mx) ** 2 for a in x)
    syy = sum((b - my) ** 2 for b in y)
    if sxx == 0.0 or syy == 0.0:
        return 0.0
    return sxy / math.sqrt(sxx * syy)


def sample(rng):
    alt = rng.choice(["less", "greater", "two-sided"])
    dtype = rng.choice([None, "float64", "float32", "int64"])
    kind = rng.choice(["random", "random", "random", "exact_neg", "exact_pos", "zero", "n2"])
    if kind == "n2":
        x = [0, 1]
        y = [1, 0] if rng.random() < 0.7 else [0, 1]
    elif kind == "zero":
        x = [0, 1, 0, 1]
        y = [0, 0, 1, 1]
    elif kind == "exact_neg":
        n = rng.choice([3, 4, 5, 8])
        x = list(range(1, n + 1))
        y = list(range(n, 0, -1))
    elif kind == "exact_pos":
        n = rng.choice([3, 4, 5, 8])
        x = list(range(1, n + 1))
        y = list(range(1, n + 1))
    else:
        n = rng.choice([3, 4, 5, 8, 12, 20])
        while True:
            if dtype == "int64":
                x = [rng.randint(-10, 10) for _ in range(n)]
                y = [rng.randint(-10, 10) for _ in range(n)]
            else:
                x = [round(rng.uniform(-10.0, 10.0), 3) for _ in range(n)]
                y = [round(rng.uniform(-10.0, 10.0), 3) for _ in range(n)]
            # Avoid constant vectors and near-zero r where p and 1-p are indistinguishable.
            if len(set(x)) > 1 and len(set(y)) > 1:
                r = _sample_r(x, y)
                if r == 0.0 or abs(r) > 1e-3:
                    break
    p = {"x": x, "y": y, "alt": alt}
    if dtype is not None:
        p["dtype"] = dtype
    return p


def applies(p):
    if len(p["x"]) < 3:
        return False
    if p["alt"] not in ("less", "greater"):
        return False
    return _sample_r(p["x"], p["y"]) < 0.0


def workaround(p):
    import numpy as np
    from scipy.stats import pearsonr

    dt = p.get("dtype")
    x = np.asarray(p["x"], dtype=dt) if dt else p["x"]
    y = np.asarray(p["y"], dtype=dt) if dt else p["y"]
    if len(p["x"]) == 2:
        return 1.0
    res = pearsonr(x, y, alternative="two-sided")
    r = float(res.statistic)
    two_sided = float(res.pvalue)
    if p["alt"] == "two-sided":
        return two_sided
    half = two_sided / 2.0
    cdf = half if r < 0 else 1.0 - half
    return cdf if p["alt"] == "less" else 1.0 - cdf
