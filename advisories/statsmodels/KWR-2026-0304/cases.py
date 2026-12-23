"""Holt's no-argument predict() skips a forecast horizon for unindexed endog."""


def cases():
    return [
        ("plain list, five-point line", True,
         {"values": [10, 20, 30, 40, 50], "datetime_index": False}),
        ("plain list, four-point line", True,
         {"values": [1, 3, 5, 7], "datetime_index": False}),
        ("plain list, six-point line", True,
         {"values": [3, 8, 13, 18, 23, 28], "datetime_index": False}),
        ("DatetimeIndex, five-point line", False,
         {"values": [10, 20, 30, 40, 50], "datetime_index": True}),
        ("DatetimeIndex, four-point line", False,
         {"values": [1, 3, 5, 7], "datetime_index": True}),
        ("DatetimeIndex, six-point line", False,
         {"values": [3, 8, 13, 18, 23, 28], "datetime_index": True}),
    ]


def observed(p):
    import pandas as pd
    from statsmodels.tsa.holtwinters import Holt

    values = p["values"]
    if p["datetime_index"]:
        index = pd.date_range("2018-01-01", periods=len(values), freq="D")
        endog = pd.Series(values, index=index)
    else:
        endog = list(values)

    fitted = Holt(endog, initialization_method="estimated").fit()
    prediction = fitted.predict()
    return float(prediction.tolist()[0])


def expected(p):
    # predict's docstring defines start as the "Zero-indexed observation number
    # at which to start forecasting, i.e., the first forecast is start".  The
    # omitted start is the first out-of-sample position, so this is an h=1
    # forecast.  Every case lies on y_t = a + b*t.  Holt's recurrences then
    # preserve level=y_t and trend=b for any smoothing parameters:
    #   level_t = alpha*y_t + (1-alpha)*(y_(t-1)+b) = y_t.
    # Consequently the next-observation forecast is simply last value + b.
    values = p["values"]
    slope = values[-1] - values[-2]
    return float(values[-1] + slope)


def same(a, b):
    # Fitting uses numerical optimization, producing small deviations from the
    # exact straight-line forecast.  The erroneous extra horizon changes every
    # trigger case by at least 2, far outside this tolerance.
    return abs(a - b) <= 1e-3 * max(1.0, abs(b))
