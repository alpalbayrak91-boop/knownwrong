"""Condition and workaround rule for KWR-2026-0188."""
import math


def _boxcox_val(y, lam):
    lam = 0.0 if lam == "log" else float(lam)
    if lam == 0.0:
        return math.log(y)
    return (y ** lam - 1.0) / lam


def sample(rng):
    n = rng.randint(4, 14)
    regime = rng.choice(("normal", "small", "large", "decreasing"))
    if regime == "normal":
        y = [round(rng.uniform(1.5, 40.0), 3) for _ in range(n)]
    elif regime == "small":
        y = [round(rng.uniform(0.05, 0.95), 4) for _ in range(n)]
    elif regime == "large":
        y = [round(rng.uniform(50.0, 400.0), 2) for _ in range(n)]
    else:
        start = rng.uniform(20.0, 80.0)
        step = rng.uniform(0.5, 3.0)
        y = [round(max(0.5, start - i * step), 3) for i in range(n)]
    # Ensure non-constant positive series (Box-Cox rejects constant data).
    if max(y) - min(y) < 1e-4:
        y[-1] = round(y[-1] + 0.5, 4)

    r = rng.random()
    if r < 0.42:
        use_boxcox = False
    elif r < 0.50:
        # Exercise the exact Box-Cox fixed point for lambda=2: (y^2 - 1)/2 == y.
        use_boxcox = 2.0
        y[-1] = 1.0 + math.sqrt(2.0)
    else:
        use_boxcox = rng.choice((-2.0, -1.0, -0.5, 0.0, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0))
        while abs(_boxcox_val(y[-1], use_boxcox) - y[-1]) < 1e-3:
            y[-1] = round(rng.uniform(1.5, 40.0), 3)
    return {"y": y, "use_boxcox": use_boxcox}


def applies(p):
    lam = p["use_boxcox"]
    if lam is False:
        return False
    vals = [float(v) for v in p["y"]]
    if max(vals) - min(vals) == 0.0:
        return False
    y_last = vals[-1]
    return abs(_boxcox_val(y_last, lam) - y_last) > 1e-9


def workaround(p):
    import numpy as np
    from statsmodels.tsa.holtwinters import ExponentialSmoothing

    y = np.asarray(p["y"], dtype=float)
    lam = p["use_boxcox"]
    if lam is not False:
        lam = 0.0 if lam == "log" else float(lam)
        z = np.log(y) if lam == 0.0 else (np.power(y, lam) - 1.0) / lam
    else:
        z = y
    fit = ExponentialSmoothing(z).fit(smoothing_level=1.0, optimized=False)
    return float(list(fit.level)[-1])
