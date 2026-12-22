"""Box-Cox ExponentialSmoothing must expose states in estimation space.

With simple exponential smoothing and smoothing_level=1, the final level is
exactly the final estimation observation. For Box-Cox lambda=0.5, that value
is 2*(sqrt(y[-1])-1), not its inverse transformation.
"""
import math


def cases():
    y_first = [4.0, 6.0, 8.0, 10.0, 12.0, 16.0]
    y_second = [2.0, 4.0, 6.0, 9.0, 16.0, 25.0]
    y_decreasing = [49.0, 36.0, 25.0, 16.0, 9.0, 4.0]
    return [
        ("sqrt Box-Cox, first increasing series", True,
         {"y": y_first, "use_boxcox": 0.5}),
        ("sqrt Box-Cox, second increasing series", True,
         {"y": y_second, "use_boxcox": 0.5}),
        ("sqrt Box-Cox, decreasing series", True,
         {"y": y_decreasing, "use_boxcox": 0.5}),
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
    # accept it at initialization. Select between those two public APIs by
    # inspecting the constructor, without relying on a version number.
    fit_kwargs = {"smoothing_level": 1.0, "optimized": False}
    if "use_boxcox" in inspect.signature(ExponentialSmoothing).parameters:
        model = ExponentialSmoothing(p["y"], use_boxcox=p["use_boxcox"])
    else:
        model = ExponentialSmoothing(p["y"])
        fit_kwargs["use_boxcox"] = p["use_boxcox"]
    fit = model.fit(**fit_kwargs)
    return float(list(fit.level)[-1])


def expected(p):
    # The documented level recursion is
    # "level[t] = alpha * z[t] + (1 - alpha) * level[t - 1]",
    # where z is the data on which the model is estimated. With alpha=1,
    # the final level is z[-1], independently of initialization. For
    # lambda=0.5, Box-Cox gives z=2*(sqrt(y)-1). Component states remain in
    # that estimation space; only fitted values are transformed back.
    y_last = float(p["y"][-1])
    if p["use_boxcox"] is False:
        return y_last
    return 2.0 * (math.sqrt(y_last) - 1.0)
