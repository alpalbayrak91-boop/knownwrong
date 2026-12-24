"""Condition and workaround rule for KWR-2026-0304."""


def sample(rng):
    model = rng.choice(("holt", "es_add", "es_mul"))
    n = rng.randint(5, 8)
    if model == "es_mul":
        a = rng.uniform(1.5, 4.0)
        r = rng.choice((1.25, 1.4, 1.5, 1.75, 2.0))
        values = [round(a * (r ** i), 4) for i in range(n)]
    else:
        a = rng.uniform(-10.0, 20.0)
        b = rng.choice((-8.0, -5.0, -3.0, 2.0, 4.0, 7.0, 10.0))
        values = [round(a + b * i, 4) for i in range(n)]

    mode = rng.choice(("list", "ndarray", "range_series", "datetime", "datetime", "explicit"))
    if mode == "explicit":
        return {"model": model, "values": values, "index": rng.choice(("list", "ndarray", "range_series")), "explicit_start": True}
    return {"model": model, "values": values, "index": mode, "explicit_start": False}


def applies(p):
    if p.get("explicit_start"):
        return False
    if p["index"] == "datetime":
        return False
    vals = p["values"]
    if p["model"] == "es_mul":
        return abs(vals[-1] - vals[-2]) > 1e-9
    return abs(vals[-1] - vals[-2]) > 1e-9


def workaround(p):
    import numpy as np
    import pandas as pd
    from statsmodels.tsa.holtwinters import ExponentialSmoothing, Holt

    values = p["values"]
    idx = p["index"]
    if idx == "datetime":
        endog = pd.Series(values, index=pd.date_range("2018-01-01", periods=len(values), freq="D"))
    elif idx == "range_series":
        endog = pd.Series(values)
    elif idx == "ndarray":
        endog = np.asarray(values, dtype=float)
    else:
        endog = list(values)

    kind = p["model"]
    if kind == "holt":
        fitted = Holt(endog, initialization_method="estimated").fit()
    elif kind == "es_add":
        fitted = ExponentialSmoothing(endog, trend="add", initialization_method="estimated").fit()
    else:
        fitted = ExponentialSmoothing(endog, trend="mul", initialization_method="estimated").fit()
    pred = fitted.predict(start=len(values))
    return float(pred.tolist()[0])
