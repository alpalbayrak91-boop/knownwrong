"""Box-Cox ExponentialSmoothing must expose states in estimation space.

With simple exponential smoothing and smoothing_level=1, the final level is
exactly the final estimation observation z[-1] = boxcox(y[-1], lam), not y[-1].
"""
import math


def cases():
    y_first = [4.0, 6.0, 8.0, 10.0, 12.0, 16.0]
    y_second = [2.0, 4.0, 6.0, 9.0, 16.0, 25.0]
    y_decreasing = [49.0, 36.0, 25.0, 16.0, 9.0, 4.0]
    return [
        ("sqrt Box-Cox (lambda=0.5), increasing series", True,
         {"y": y_first, "use_boxcox": 0.5}),
        ("log Box-Cox (lambda=0.0), increasing series", True,
         {"y": y_second, "use_boxcox": 0.0}),
        ("unit Box-Cox (lambda=1.0), shifts by -1", True,
         {"y": y_first, "use_boxcox": 1.0}),
        ("square Box-Cox (lambda=2.0), decreasing series", True,
         {"y": y_decreasing, "use_boxcox": 2.0}),
        ("no Box-Cox, first increasing series", False,
         {"y": y_first, "use_boxcox": False}),
        ("no Box-Cox, second increasing series", False,
         {"y": y_second, "use_boxcox": False}),
        ("no Box-Cox, decreasing series", False,
         {"y": y_decreasing, "use_boxcox": False}),
    ]


def observed(p):
    import inspect
    from statsmodels.tsa.holtwinters import ExponentialSmoothing

    # Older releases accept use_boxcox only in fit, while newer releases
    # accept it at initialization.
    fit_kwargs = {"smoothing_level": 1.0, "optimized": False}
    if "use_boxcox" in inspect.signature(ExponentialSmoothing).parameters:
        model = ExponentialSmoothing(p["y"], use_boxcox=p["use_boxcox"])
    else:
        model = ExponentialSmoothing(p["y"])
        fit_kwargs["use_boxcox"] = p["use_boxcox"]
    fit = model.fit(**fit_kwargs)
    return float(list(fit.level)[-1])


def expected(p):
    # With alpha=1, level[-1] equals the final estimation observation z[-1].
    y_last = float(p["y"][-1])
    lam = p["use_boxcox"]
    if lam is False:
        return y_last
    lam = 0.0 if lam == "log" else float(lam)
    if lam == 0.0:
        return math.log(y_last)
    return (y_last ** lam - 1.0) / lam


def same(a, b):
    # Allow tiny floating-point roundoff from Box-Cox / inverse transforms.
    return math.isclose(a, b, rel_tol=1e-9, abs_tol=1e-9)
