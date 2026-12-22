"""statsmodels GLMResults.llnull ignores the exposure when building the null model."""
import math


def cases():
    # Poisson GLM with a single constant regressor and a non-constant exposure.
    # y is kept away from the exposure-proportional line so the fit is not a
    # perfect-separation boundary case (which raises on 0.11.1).
    return [
        ("exposure varies, y = exposure + 1", True,
         {"y": [3, 5, 7, 9], "exposure": [2, 4, 6, 8]}),
        ("exposure varies, y = 2*exposure + 1", True,
         {"y": [5, 9, 13, 17], "exposure": [2, 4, 6, 8]}),
        ("exposure varies, y = exposure/2 + 1", True,
         {"y": [2, 3, 4, 5], "exposure": [2, 4, 6, 8]}),
        ("constant exposure", False,
         {"y": [2, 4, 6, 8], "exposure": [3, 3, 3, 3]}),
        ("no exposure (all ones)", False,
         {"y": [2, 4, 6, 8], "exposure": [1, 1, 1, 1]}),
        ("constant exposure, other level", False,
         {"y": [4, 8, 12, 16], "exposure": [5, 5, 5, 5]}),
    ]


def observed(p):
    import numpy as np
    import statsmodels.api as sm
    y = np.asarray(p["y"], dtype=float)
    exposure = np.asarray(p["exposure"], dtype=float)
    X = np.ones((len(y), 1))
    res = sm.GLM(y, X, exposure=exposure, family=sm.families.Poisson()).fit()
    return float(res.llnull)


def expected(p):
    # Poisson log-likelihood: sum_i [ y_i*log(mu_i) - mu_i - log(y_i!) ].
    # The null model has a constant regressor and the same exposure, so mu_i = exp(b)*e_i.
    # Its score equation sum_i (y_i - exp(b)*e_i) = 0 gives exp(b) = sum(y)/sum(e).
    # (Documented rule: llnull is the log-likelihood of the model with a constant as the
    # only regressor, fit with the same exposure as the original model.)
    y = p["y"]
    e = p["exposure"]
    rate = sum(y) / sum(e)
    total = 0.0
    for yi, ei in zip(y, e):
        mu = rate * ei
        total += yi * math.log(mu) - mu - math.lgamma(yi + 1)
    return total
