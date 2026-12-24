"""Condition and workaround rule for KWR-2026-0188."""
import math


def _boxcox_val(y, lam):
    if lam == 0.0:
        return math.log(y)
    return (y ** lam - 1.0) / lam


def sample(rng):
    n = rng.randint(6, 12)
    y = [round(rng.uniform(1.5, 40.0), 2) for _ in range(n)]
    if rng.random() < 0.5:
        use_boxcox = False
    else:
        use_boxcox = rng.choice((-0.5, 0.0, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0))
        # Avoid the isolated positive fixed point where boxcox(y[-1], lam) == y[-1].
        while abs(_boxcox_val(y[-1], use_boxcox) - y[-1]) < 1e-3:
            y[-1] = round(rng.uniform(1.5, 40.0), 2)
    return {"y": y, "use_boxcox": use_boxcox}


def applies(p):
    lam = p["use_boxcox"]
    if lam is False:
        return False
    y_last = float(p["y"][-1])
    return abs(_boxcox_val(y_last, float(lam)) - y_last) > 1e-9


def workaround(p):
    import numpy as np
    from statsmodels.tsa.holtwinters import ExponentialSmoothing

    y = np.asarray(p["y"], dtype=float)
    lam = p["use_boxcox"]
    if lam is not False:
        lam = float(lam)
        z = np.log(y) if lam == 0.0 else (np.power(y, lam) - 1.0) / lam
    else:
        z = y
    fit = ExponentialSmoothing(z).fit(smoothing_level=1.0, optimized=False)
    return float(list(fit.level)[-1])
