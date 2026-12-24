"""Condition and workaround rule for KWR-2026-0055."""


def sample(rng):
    n = rng.randint(18, 28)
    level = rng.choice((-15.0, -5.0, 2.0, 10.0, 50.0))
    y = [round(level + rng.uniform(-3.0, 3.0), 2) for _ in range(n)]
    x = [round(rng.uniform(-5.0, 10.0), 2) for _ in range(n)]
    lags = rng.randint(1, 3)
    xlags = rng.randint(1, 3)
    trend = rng.choice(("n", "c", "ct"))
    mode = rng.choice(("ardl", "ardl", "from_ardl", "direct_uecm"))
    return {"y": y, "x": x, "lags": lags, "xlags": xlags, "mode": mode, "trend": trend}


def applies(p):
    if p["mode"] == "ardl":
        return False
    start = max(p["lags"], p["xlags"])
    # Bug shifts resid[t] by y[t-1]; wrong whenever lagged endog is not all zero.
    return any(v != 0.0 for v in p["y"][start - 1 : -1])


def workaround(p):
    import numpy as np
    from statsmodels.tsa.ardl import ARDL, UECM

    y = np.asarray(p["y"], dtype=float).reshape(-1, 1)
    x = np.asarray(p["x"], dtype=float).reshape(-1, 1)
    mode = p["mode"]
    trend = p.get("trend", "c")
    if mode == "ardl":
        fit = ARDL(y, p["lags"], x, p["xlags"], trend=trend).fit()
        return np.asarray(fit.resid, dtype=float).reshape(-1).tolist()
    if mode == "from_ardl":
        fit = UECM.from_ardl(ARDL(y, p["lags"], x, p["xlags"], trend=trend)).fit()
    else:
        fit = UECM(y, p["lags"], x, p["xlags"], trend=trend).fit()
    fitted = np.asarray(fit.fittedvalues, dtype=float).reshape(-1)
    dy = np.diff(y.reshape(-1))[-len(fitted):]
    return (dy - fitted).tolist()
