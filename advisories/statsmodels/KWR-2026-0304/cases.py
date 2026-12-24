"""Holt and ExponentialSmoothing predict(start=None) skips a horizon without a dated freq."""


def cases():
    return [
        ("Holt plain list, five-point line", True,
         {"model": "holt", "values": [10, 20, 30, 40, 50], "index": "list", "explicit_start": False}),
        ("Holt ndarray, four-point line", True,
         {"model": "holt", "values": [1, 3, 5, 7], "index": "ndarray", "explicit_start": False}),
        ("Holt default RangeIndex Series", True,
         {"model": "holt", "values": [3, 8, 13, 18, 23, 28], "index": "range_series", "explicit_start": False}),
        ("ExponentialSmoothing trend=add, plain list", True,
         {"model": "es_add", "values": [10, 20, 30, 40, 50], "index": "list", "explicit_start": False}),
        ("ExponentialSmoothing trend=mul, plain list", True,
         {"model": "es_mul", "values": [2, 4, 8, 16, 32], "index": "list", "explicit_start": False}),
        ("Holt DatetimeIndex, five-point line", False,
         {"model": "holt", "values": [10, 20, 30, 40, 50], "index": "datetime", "explicit_start": False}),
        ("ExponentialSmoothing trend=add, DatetimeIndex", False,
         {"model": "es_add", "values": [10, 20, 30, 40, 50], "index": "datetime", "explicit_start": False}),
        ("ExponentialSmoothing trend=mul, DatetimeIndex", False,
         {"model": "es_mul", "values": [2, 4, 8, 16, 32], "index": "datetime", "explicit_start": False}),
        ("Holt plain list, explicit start=len(endog)", False,
         {"model": "holt", "values": [10, 20, 30, 40, 50], "index": "list", "explicit_start": True}),
    ]


def _make_endog(p):
    import numpy as np
    import pandas as pd

    values = p["values"]
    idx = p["index"]
    if idx == "datetime":
        return pd.Series(values, index=pd.date_range("2018-01-01", periods=len(values), freq="D"))
    if idx == "range_series":
        return pd.Series(values)
    if idx == "ndarray":
        return np.asarray(values, dtype=float)
    return list(values)


def observed(p):
    from statsmodels.tsa.holtwinters import ExponentialSmoothing, Holt

    endog = _make_endog(p)
    kind = p["model"]
    if kind == "holt":
        fitted = Holt(endog, initialization_method="estimated").fit()
    elif kind == "es_add":
        fitted = ExponentialSmoothing(endog, trend="add", initialization_method="estimated").fit()
    elif kind == "es_mul":
        fitted = ExponentialSmoothing(endog, trend="mul", initialization_method="estimated").fit()
    else:
        raise ValueError(kind)

    if p.get("explicit_start"):
        pred = fitted.predict(start=len(p["values"]))
    else:
        pred = fitted.predict()
    return float(pred.tolist()[0])


def expected(p):
    # Linear series y_t = a + b*t (additive) or geometric y_t = a * r^t (multiplicative):
    # h=1 forecast is y[-1] + b (additive) or y[-1] * r (multiplicative).
    values = p["values"]
    if p["model"] == "es_mul":
        ratio = float(values[-1]) / float(values[-2])
        return float(values[-1]) * ratio
    slope = float(values[-1]) - float(values[-2])
    return float(values[-1]) + slope


def same(a, b):
    # Numerical optimization causes tiny deviations (~1e-4) on exact lines/geometrics;
    # the skipped-horizon bug shifts the forecast by a full step (>= 1).
    return abs(a - b) <= 1e-2 * max(1.0, abs(b))
