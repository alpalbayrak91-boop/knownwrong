"""Old LassoLarsIC uses var(y) as the noise variance in AIC/BIC."""
import math


def cases():
    x6 = [[float(v)] for v in range(6)]
    y_shift = [5.0, 8.0, 11.0, 14.0, 17.0, 20.0]
    y_noisy = [6.0, 7.0, 11.0, 14.0, 16.0, 21.0]

    near_x = [[0.0], [0.0], [2.0], [2.0]]
    near_y = [0.0, -2.0, 0.0, 2.0]

    return [
        ("AIC, shifted response, no intercept", True,
         {"X": x6, "y": y_shift, "criterion": "aic", "fit_intercept": False, "normalize": False}),
        ("BIC, shifted response, no intercept", True,
         {"X": x6, "y": y_shift, "criterion": "bic", "fit_intercept": False, "normalize": False}),
        ("AIC, noisy response, intercept fitted", True,
         {"X": x6, "y": y_noisy, "criterion": "aic", "fit_intercept": True, "normalize": False}),
        ("near miss: AIC, equal variance estimates, no intercept", False,
         {"X": near_x, "y": near_y, "criterion": "aic", "fit_intercept": False, "normalize": False}),
        ("near miss: BIC, equal variance estimates, no intercept", False,
         {"X": near_x, "y": near_y, "criterion": "bic", "fit_intercept": False, "normalize": False}),
        ("near miss: BIC, equal variance estimates, intercept fitted", False,
         {"X": near_x, "y": near_y, "criterion": "bic", "fit_intercept": True, "normalize": False}),
    ]


def observed(p):
    from sklearn.linear_model import LassoLarsIC

    model = LassoLarsIC(
        criterion=p["criterion"],
        fit_intercept=p["fit_intercept"],
        copy_X=p.get("copy_X", True),
        positive=p.get("positive", False),
    )
    if "normalize" in model.get_params():
        model.set_params(normalize=p.get("normalize", False))
    model.fit(p["X"], p["y"])
    return float(model.criterion_[-1] - model.criterion_[0])


def expected(p):
    x = [row[0] for row in p["X"]]
    y = p["y"]
    n = len(y)

    if p["fit_intercept"]:
        mean_x = sum(x) / n
        mean_y = sum(y) / n
        xc = [v - mean_x for v in x]
        yc = [v - mean_y for v in y]
        sxx = sum(v * v for v in xc)
        sxy = sum(xc[i] * yc[i] for i in range(n))
        slope = sxy / sxx
        intercept = mean_y - slope * mean_x
        residuals = [y[i] - intercept - slope * x[i] for i in range(n)]
        rss0 = sum(v * v for v in yc)
        q = 2
    else:
        sxx = sum(v * v for v in x)
        sxy = sum(x[i] * y[i] for i in range(n))
        slope = sxy / sxx
        residuals = [y[i] - slope * x[i] for i in range(n)]
        rss0 = sum(v * v for v in y)
        q = 1

    rss = sum(v * v for v in residuals)
    noise_variance = rss / (n - q)
    K = 2.0 if p["criterion"] == "aic" else math.log(n)
    return (rss - rss0) / noise_variance + K


def same(a, b):
    return abs(a - b) <= 1e-8 * max(1.0, abs(a), abs(b))
