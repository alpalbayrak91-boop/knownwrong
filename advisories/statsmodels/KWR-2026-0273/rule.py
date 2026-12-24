import math
import random


def _collapses(x, y, frac, it):
    if it < 1:
        return False
    n = len(x)
    k = max(2, min(n, int(math.floor(frac * n + 1e-12))))

    def fit(robustness):
        out = []
        for xi in x:
            h = sorted(abs(xj - xi) for xj in x)[k - 1]
            sw = swx = swxx = swy = swxy = 0.0
            for j in range(n):
                dx = x[j] - xi
                if h == 0.0:
                    w = robustness[j] if dx == 0.0 else 0.0
                else:
                    u = abs(dx) / h
                    if u >= 1.0:
                        continue
                    w = robustness[j] * (1.0 - u ** 3) ** 3
                sw += w
                swx += w * dx
                swxx += w * dx * dx
                swy += w * y[j]
                swxy += w * dx * y[j]
            if sw == 0.0:
                out.append(0.0)
                continue
            det = sw * swxx - swx * swx
            if det == 0.0:
                out.append(swy / sw)
            else:
                out.append((swxx * swy - swx * swxy) / det)
        return out

    max_y = max(abs(v) for v in y) if y else 1.0
    out = fit([1.0] * n)
    for _ in range(it):
        abs_r = sorted(abs(y[j] - out[j]) for j in range(n))
        median = abs_r[n // 2] if n % 2 else 0.5 * (abs_r[n // 2 - 1] + abs_r[n // 2])
        mean_abs = sum(abs_r) / n
        if mean_abs > 1e-12 * max(1.0, max_y) and 6.0 * median < 1e-7 * mean_abs:
            return True
        scale = 6.0 * median
        if scale == 0.0:
            return False
        rob = [(1.0 - (r / scale) ** 2) ** 2 if abs(r) < scale else 0.0 for r in (y[j] - out[j] for j in range(n))]
        out = fit(rob)
    return False


def sample(rng: random.Random):
    n = rng.choice([14, 16, 18, 20, 22])
    x = [float(i) for i in range(n)]
    kind = rng.choice(["step", "step", "step_tiny", "const_out", "quad", "linear", "noisy"])
    if kind == "step":
        cut = n // 2
        amp = rng.choice([1.0, 2.5, 1e-6])
        y = [0.0] * cut + [amp] * (n - cut)
        frac = rng.choice([0.35, 0.4, 0.5, 2.0 / 3.0, 0.8])
        it = rng.choice([0, 1, 2, 3, 4])
    elif kind == "step_tiny":
        cut = n // 2
        y = [0.0] * (cut - 1) + [1e-10] + [1.0] * (n - cut)
        frac = rng.choice([0.5, 2.0 / 3.0])
        it = rng.choice([1, 2, 3])
    elif kind == "const_out":
        y = [0.0] * (n - 1) + [rng.choice([10.0, 50.0, 100.0])]
        frac = rng.choice([0.5, 2.0 / 3.0])
        it = rng.choice([0, 1, 2, 3])
    elif kind == "quad":
        a = rng.uniform(0.5, 2.0)
        b = rng.uniform(0.01, 0.1)
        y = [a + 0.05 * i + b * i * i for i in range(n)]
        frac = rng.choice([0.5, 2.0 / 3.0, 0.8])
        it = rng.choice([0, 1, 2, 3])
    elif kind == "linear":
        m = rng.uniform(0.5, 3.0)
        c = rng.uniform(-2.0, 2.0)
        y = [m * i + c for i in range(n)]
        frac = rng.choice([0.5, 2.0 / 3.0])
        it = rng.choice([0, 1, 2, 3])
    else:
        y = [0.1 * i + rng.gauss(0.0, 0.5) for i in range(n)]
        frac = rng.choice([0.5, 2.0 / 3.0])
        it = rng.choice([0, 1, 2, 3])
    return {
        "x": x,
        "y": y,
        "frac": frac,
        "it": it,
        "return_sorted": rng.choice([False, True]),
        "api": rng.choice(["smoothers", "sm"]),
    }


def applies(p):
    return _collapses(p["x"], p["y"], p["frac"], p["it"])


def workaround(p):
    import numpy as np
    if p.get("api") == "sm":
        import statsmodels.api as sm
        fn = sm.nonparametric.lowess
    else:
        from statsmodels.nonparametric.smoothers_lowess import lowess as fn

    y = np.asarray(p["y"], dtype=float)
    x = np.asarray(p["x"], dtype=float)
    out = fn(y, x, frac=p["frac"], it=0, return_sorted=False)
    for k in range(1, p["it"] + 1):
        r = np.abs(y - out)
        mean_r = float(np.mean(r))
        if mean_r > 0.0 and 6.0 * float(np.median(r)) < 1e-7 * mean_r:
            break
        out = fn(y, x, frac=p["frac"], it=k, return_sorted=False)
    if p.get("return_sorted", False):
        order = np.argsort(x, kind="mergesort")
        return [float(out[i]) for i in order]
    return [float(v) for v in out]
