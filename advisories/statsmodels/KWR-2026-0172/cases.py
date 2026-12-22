"""statsmodels ETSModel.fit() applies the initial seasonal states in reverse order."""


def cases():
    return [
        ("add, known seasonal, period 4", True,
         {"seasonal": "add", "period": 4, "init": [10.0, 0.0, -5.0, 2.0]}),
        ("add, known seasonal, period 3", True,
         {"seasonal": "add", "period": 3, "init": [1.0, 2.0, 3.0]}),
        ("add, known seasonal, period 5", True,
         {"seasonal": "add", "period": 5, "init": [4.0, -1.0, 0.5, 2.0, -3.0]}),
        ("add, symmetric seasonal (order irrelevant)", False,
         {"seasonal": "add", "period": 4, "init": [1.0, 2.0, 2.0, 1.0]}),
        ("add, constant seasonal", False,
         {"seasonal": "add", "period": 3, "init": [2.0, 2.0, 2.0]}),
        ("add, period 2, symmetric", False,
         {"seasonal": "add", "period": 2, "init": [3.0, 3.0]}),
    ]


def observed(p):
    import numpy as np
    from statsmodels.tsa.exponential_smoothing.ets import ETSModel

    m = p["period"]
    # A perfectly periodic series: the seasonal pattern repeats exactly, so the
    # seasonal states should stay at their initial values.
    endog = np.tile(np.asarray(p["init"], dtype=float), 3)
    model = ETSModel(
        endog,
        error="add",
        trend=None,
        seasonal=p["seasonal"],
        seasonal_periods=m,
        initialization_method="known",
        initial_level=1.0,
        initial_seasonal=np.asarray(p["init"], dtype=float),
    )
    res = model.fit(disp=False)
    # The first m seasonal states of the fitted model, in time order.
    return [float(v) for v in res.season[:m]]


def expected(p):
    # The series is exactly periodic with period m and the initial seasonal states
    # are given as the pattern for the first m observations. With no trend and a
    # small/zero seasonal smoothing the fitted seasonal states for the first cycle
    # must reproduce that pattern in the order supplied (the documented meaning of
    # initial_seasonal: "the initial seasonal component, one value per period").
    return [float(v) for v in p["init"]]


def same(a, b):
    # The fitted states differ from the initial pattern only by the tiny
    # smoothing update (gamma ~ 1e-4), so compare with a loose tolerance.
    return all(abs(x - y) <= 1e-2 * max(1.0, abs(y)) for x, y in zip(a, b))
