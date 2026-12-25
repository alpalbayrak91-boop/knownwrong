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
    dtype = rng.choice([None, "float64", "float32", "int64", "int32"])
    kind = rng.choice([
        "random", "random", "random", "near_zero_neg",
        "exact_neg", "exact_pos", "zero", "n2",
    ])
    if kind == "n2":
        x = [0, 1]
        y = [1, 0] if rng.random() < 0.7 else [0, 1]
    elif kind == "zero":
        k = rng.choice([1, 2, 3])
        x = [0, 1, 0, 1] * k
        y = [0, 0, 1, 1] * k
    elif kind == "near_zero_neg":
        k = rng.choice([1, 2, 4])
        eps = rng.choice([1e-7, 1e-6, 1e-4, 5e-3])
        x = [1.0, -1.0, 1.0, -1.0] * k
        y = [1.0 - eps, 1.0 + eps, -1.0, -1.0] + [1.0, 1.0, -1.0, -1.0] * (k - 1)
        dtype = "float64"
    elif kind == "exact_neg":
        n = rng.choice([3, 4, 5, 8, 12])
        x = list(range(1, n + 1))
        y = list(range(n, 0, -1))
    elif kind == "exact_pos":
        n = rng.choice([3, 4, 5, 8])
        x = list(range(1, n + 1))
        y = list(range(1, n + 1))
    else:
        n = rng.choice([3, 4, 5, 8, 12, 20])
        while True:
            if dtype in ("int64", "int32"):
                x = [rng.randint(-15, 15) for _ in range(n)]
                y = [rng.randint(-15, 15) for _ in range(n)]
            else:
                # Use binary-friendly quarters for float32 so float32 and float64 signs of r agree.
                step = 0.25 if dtype == "float32" else 0.001
                x = [round(rng.randint(-40, 40) * step, 3) for _ in range(n)]
                y = [round(rng.randint(-40, 40) * step, 3) for _ in range(n)]
            if len(set(x)) > 1 and len(set(y)) > 1:
                if dtype != "float32" or abs(_sample_r(x, y)) > 1e-5 or _sample_r(x, y) == 0.0:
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
