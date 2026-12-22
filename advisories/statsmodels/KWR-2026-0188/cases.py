"""Box-Cox ExponentialSmoothing must expose states in estimation space.

With simple exponential smoothing and smoothing_level=1, the final level is
exactly the final estimation observation. It must therefore be the final
Box-Cox-transformed value, not its inverse transformation.
"""
import math


def cases():
    y_sqrt = [4.0, 6.0, 8.0, 10.0, 12.0, 16.0]
    y_shift = [2.0, 2.5, 3.0, 3.5, 4.0, 5.0]
    y_square = [1.5, 2.0, 2.2, 2.8, 3.2, 4.0]
    return [
        ("sqrt Box-Cox, lambda=0.5", True,
         {"y": y_sqrt, "use_boxcox": 0.5}),
        ("identity-shift Box-Cox, lambda=1", True,
         {"y": y_shift, "use_boxcox": 1.0}),
        ("quadratic Box-Cox, lambda=2", True,
         {"y": y_square, "use_boxcox": 2.0}),
        ("no Box-Cox, sqrt-case series", False,
         {"y": y_sqrt, "use_boxcox": False}),
        ("no Box-Cox, identity-shift-case series", False,
         {"y": y_shift, "use_boxcox": False}),
        ("no Box-Cox, quadratic-case series", False,
         {"y": y_square, "use_boxcox": False}),
    ]


def observed(p):
    import inspect
    from statsmodels.tsa.holtwinters import ExponentialSmoothing

    # Newer releases accept use_boxcox only at initialization. Their fit
    # signature can still contain the deprecated argument, so inspect the
    # constructor rather than fit to select the supported public API.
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
    # where z is the data on which the model is estimated. With alpha=1 the
    # final level is z[-1], independently of initialization. The Box-Cox
    # estimation data are z=(y**lam-1)/lam, or log(y) when lam=0. Component
    # states remain in that space; only fitted values are transformed back.
    y_last = float(p["y"][-1])
    if p["use_boxcox"] is False:
        return y_last
    lam = float(p["use_boxcox"])
    if lam == 0.0:
        return math.log(y_last)
    return (y_last ** lam - 1.0) / lam
