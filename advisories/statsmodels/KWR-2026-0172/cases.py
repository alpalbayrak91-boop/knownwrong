"""statsmodels ETSModel applies initial seasonal states in reverse order."""
import math


def cases():
    return [
        ("add, known seasonal, period 4", True,
         {"seasonal": "add", "init_method": "known", "method": "fit",
          "level": 10.0, "init": [10.0, 0.0, -5.0, 2.0]}),
        ("mul, known seasonal, period 4", True,
         {"seasonal": "mul", "init_method": "known", "method": "fit",
          "level": 10.0, "init": [1.4, 0.8, 0.6, 1.2]}),
        ("add, heuristic seasonal, period 4", True,
         {"seasonal": "add", "init_method": "heuristic", "method": "smooth",
          "level": 10.0, "init": [10.0, 0.0, -5.0, 2.0]}),
        ("mul, heuristic seasonal, period 4", True,
         {"seasonal": "mul", "init_method": "heuristic", "method": "smooth",
          "level": 10.0, "init": [1.4, 0.8, 0.6, 1.2]}),
        ("add, known seasonal, period 5, smooth", True,
         {"seasonal": "add", "init_method": "known", "method": "smooth",
          "level": 20.0, "init": [4.0, -1.0, 0.5, 2.0, -3.0]}),
        ("add, symmetric seasonal (palindrome, order irrelevant)", False,
         {"seasonal": "add", "init_method": "known", "method": "smooth",
          "level": 10.0, "init": [1.0, 2.0, 2.0, 1.0]}),
        ("mul, symmetric seasonal (palindrome, order irrelevant)", False,
         {"seasonal": "mul", "init_method": "known", "method": "smooth",
          "level": 10.0, "init": [1.2, 0.8, 0.8, 1.2]}),
        ("add, heuristic symmetric seasonal", False,
         {"seasonal": "add", "init_method": "heuristic", "method": "smooth",
          "level": 10.0, "init": [3.0, -3.0, -3.0, 3.0]}),
        ("add, constant seasonal", False,
         {"seasonal": "add", "init_method": "known", "method": "smooth",
          "level": 10.0, "init": [2.0, 2.0, 2.0]}),
    ]


def _make_endog(p):
    import numpy as np
    init = np.asarray(p["init"], dtype=float)
    level = float(p["level"])
    cycle = (init + level) if p["seasonal"] == "add" else (init * level)
    # Heuristic initialization requires at least 10 observations (matters for period 2).
    min_obs = 10 + 2 * (len(init) // 2)
    reps = max(4, (min_obs + len(init) - 1) // len(init))
    return np.tile(cycle, reps)


def observed(p):
    import numpy as np
    from statsmodels.tsa.exponential_smoothing.ets import ETSModel

    m = len(p["init"])
    endog = _make_endog(p)
    kw = dict(
        error="add",
        trend=None,
        seasonal=p["seasonal"],
        seasonal_periods=m,
        initialization_method=p["init_method"],
    )
    if p["init_method"] == "known":
        kw["initial_level"] = float(p["level"])
        kw["initial_seasonal"] = np.asarray(p["init"], dtype=float)
    model = ETSModel(endog, **kw)
    if p.get("method", "smooth") == "fit":
        res = model.fit(disp=False)
    else:
        res = model.smooth([0.0001, 0.0001])
    return [float(v) for v in res.fittedvalues[:m]]


def expected(p):
    # For an exact periodic series initialized with its true level and seasonal
    # pattern, the first-cycle one-step-ahead fitted values equal the series.
    level = float(p["level"])
    if p["seasonal"] == "add":
        return [level + float(v) for v in p["init"]]
    return [level * float(v) for v in p["init"]]


def same(a, b):
    # Exact periodic series has ~1e-12 residual on fixed releases; 1e-5 avoids false passes
    # on small seasonal amplitudes at large levels (previously 1e-2 hid real reversals).
    if isinstance(a, list):
        return len(a) == len(b) and all(same(x, y) for x, y in zip(a, b))
    return math.isclose(a, b, rel_tol=1e-5, abs_tol=1e-5)
