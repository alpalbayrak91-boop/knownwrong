"""Old LassoLarsIC uses var(y) as the noise variance in AIC/BIC.

observed() returns the full-model minus empty-model criterion contrast. The
additive constant in Gaussian AIC/BIC cancels in this contrast, which is what
matters when choosing alpha. In the near misses, var(y) equals the unbiased
full-OLS noise variance, so the old denominator gives the correct contrast.
"""
import math


def cases():
    x6 = [[float(v)] for v in range(6)]
    y_shift = [5.0, 8.0, 11.0, 14.0, 17.0, 20.0]
    # The same linear signal plus residuals orthogonal to x and the intercept.
    y_noisy = [6.0, 7.0, 11.0, 14.0, 16.0, 21.0]

    near_x = [[0.0], [0.0], [2.0], [2.0]]
    near_y = [0.0, -2.0, 0.0, 2.0]
    # Here var(y) = 2. Without an intercept the full-OLS estimate is
    # 6/(4-1) = 2; with an intercept it is 4/(4-2) = 2.

    return [
        ("AIC, shifted response, no intercept", True,
         {"X": x6, "y": y_shift, "criterion": "aic",
          "fit_intercept": False}),
        ("BIC, shifted response, no intercept", True,
         {"X": x6, "y": y_shift, "criterion": "bic",
          "fit_intercept": False}),
        ("AIC, noisy response, intercept fitted", True,
         {"X": x6, "y": y_noisy, "criterion": "aic",
          "fit_intercept": True}),
        ("near miss: AIC, equal variance estimates, no intercept", False,
         {"X": near_x, "y": near_y, "criterion": "aic",
          "fit_intercept": False}),
        ("near miss: BIC, equal variance estimates, no intercept", False,
         {"X": near_x, "y": near_y, "criterion": "bic",
          "fit_intercept": False}),
        ("near miss: BIC, equal variance estimates, intercept fitted", False,
         {"X": near_x, "y": near_y, "criterion": "bic",
          "fit_intercept": True}),
    ]


def observed(p):
    from sklearn.linear_model import LassoLarsIC
    model = LassoLarsIC(
        criterion=p["criterion"], fit_intercept=p["fit_intercept"]
    )
    model.fit(p["X"], p["y"])
    return float(model.criterion_[-1] - model.criterion_[0])


def expected(p):
    # Gaussian AIC/BIC use "-2 log(L) + K*df". For fixed noise variance s2,
    #   -2 log(L) = n*log(2*pi*s2) + RSS/s2,
    # where K=2 for AIC and K=log(n) for BIC. The unbiased full-OLS estimate
    # is s2 = RSS/(n-q), with q=1 without an intercept and q=2 with one.
    #
    # These one-feature LARS paths have an empty endpoint (df=0, RSS0) and a
    # full-OLS endpoint (df=1, RSS). Subtracting the two criteria cancels the
    # logarithmic constant, leaving (RSS-RSS0)/s2 + K.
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
        residuals = [
            y[i] - intercept - slope * x[i] for i in range(n)
        ]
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
