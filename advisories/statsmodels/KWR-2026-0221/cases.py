"""Discrete models routing through _get_robustcov_results drop use_t=True under nonrobust covariance.

The public confidence interval is divided by its standard error here, exposing
the reference-distribution critical value without requiring a second model fit.
"""
import math
from statistics import NormalDist


AFFECTED_MODELS = (
    "NegativeBinomial",
    "NegativeBinomialP",
    "GeneralizedPoisson",
    "ZeroInflatedPoisson",
    "ZeroInflatedNegativeBinomialP",
    "ZeroInflatedGeneralizedPoisson",
    "TruncatedLFPoisson",
    "TruncatedLFNegativeBinomialP",
)


def cases():
    return [
        ("NegativeBinomial default nonrobust, use_t=True", True,
         {"model": "NegativeBinomial", "loglike_method": "nb2", "cov_type": None, "use_t": True, "n": 60}),
        ("NegativeBinomial nb1 explicit nonrobust, use_t=True", True,
         {"model": "NegativeBinomial", "loglike_method": "nb1", "cov_type": "nonrobust", "use_t": True, "n": 48}),
        ("GeneralizedPoisson default nonrobust, use_t=True", True,
         {"model": "GeneralizedPoisson", "p": 1, "cov_type": None, "use_t": True, "n": 60}),
        ("ZeroInflatedPoisson nonrobust, use_t=True", True,
         {"model": "ZeroInflatedPoisson", "cov_type": "nonrobust", "use_t": True, "n": 60}),
        ("ZeroInflatedNegativeBinomialP default nonrobust, use_t=True", True,
         {"model": "ZeroInflatedNegativeBinomialP", "cov_type": None, "use_t": True, "n": 60}),
        ("TruncatedLFPoisson default nonrobust, use_t=True", True,
         {"model": "TruncatedLFPoisson", "cov_type": None, "use_t": True, "n": 60}),
        ("near miss: NegativeBinomial HC0 honors use_t=True", False,
         {"model": "NegativeBinomial", "loglike_method": "nb2", "cov_type": "HC0", "use_t": True, "n": 60}),
        ("near miss: NegativeBinomial nonrobust use_t=False", False,
         {"model": "NegativeBinomial", "loglike_method": "nb2", "cov_type": "nonrobust", "use_t": False, "n": 60}),
        ("near miss: Poisson honors use_t=True", False,
         {"model": "Poisson", "cov_type": "nonrobust", "use_t": True, "n": 60}),
        ("near miss: Logit honors use_t=True", False,
         {"model": "Logit", "cov_type": "nonrobust", "use_t": True, "n": 60}),
    ]


def _data(n, model):
    x = [-1.0 + 2.0 * i / (n - 1) for i in range(n)]
    if model == "Logit":
        y = [1.0 if (i % 3 == 0 or (x[i] > 0.2 and i % 2 == 0)) else 0.0 for i in range(n)]
    elif model in ("TruncatedLFPoisson", "TruncatedLFNegativeBinomialP"):
        pattern = (1, 2, 3, 4, 5, 8)
        y = [float(pattern[i % len(pattern)]) for i in range(n)]
    elif model == "ZeroInflatedNegativeBinomialP":
        pattern = (0, 0, 0, 1, 2, 6)
        y = [float(pattern[i % len(pattern)]) for i in range(n)]
    else:
        pattern = (0, 1, 2, 3, 5, 8)
        y = [float(pattern[i % len(pattern)]) for i in range(n)]
    return x, y


def _fit(p):
    import numpy as np
    import statsmodels.api as sm
    from statsmodels.discrete.count_model import (
        ZeroInflatedGeneralizedPoisson, ZeroInflatedNegativeBinomialP, ZeroInflatedPoisson,
    )
    from statsmodels.discrete.discrete_model import (
        GeneralizedPoisson, Logit, NegativeBinomial, NegativeBinomialP, Poisson,
    )
    from statsmodels.discrete.truncated_model import TruncatedLFNegativeBinomialP, TruncatedLFPoisson

    x, y = _data(p["n"], p["model"])
    X = sm.add_constant(np.asarray(x, dtype=float))
    ya = np.asarray(y, dtype=float)
    if p.get("container") == "pandas":
        import pandas as pd

        ya = pd.Series(ya, name="y")
        X = pd.DataFrame(X, columns=["const", "x"])
    m = p["model"]
    if m == "NegativeBinomial":
        mod = NegativeBinomial(ya, X, loglike_method=p.get("loglike_method", "nb2"))
        kw = {"disp": 0, "method": "newton", "maxiter": 200}
    elif m == "NegativeBinomialP":
        mod = NegativeBinomialP(ya, X, p=p.get("p", 2))
        kw = {"disp": 0, "method": "bfgs", "maxiter": 200}
    elif m == "GeneralizedPoisson":
        mod = GeneralizedPoisson(ya, X, p=p.get("p", 1))
        kw = {"disp": 0, "method": "bfgs", "maxiter": 200}
    elif m == "ZeroInflatedPoisson":
        mod = ZeroInflatedPoisson(ya, X)
        kw = {"disp": 0, "method": "bfgs", "maxiter": 200}
    elif m == "ZeroInflatedNegativeBinomialP":
        mod = ZeroInflatedNegativeBinomialP(ya, X)
        kw = {"disp": 0, "method": "bfgs", "maxiter": 300}
    elif m == "ZeroInflatedGeneralizedPoisson":
        mod = ZeroInflatedGeneralizedPoisson(ya, X)
        kw = {"disp": 0, "method": "bfgs", "maxiter": 200}
    elif m == "TruncatedLFPoisson":
        mod = TruncatedLFPoisson(ya, X)
        kw = {"disp": 0, "method": "bfgs", "maxiter": 200}
    elif m == "TruncatedLFNegativeBinomialP":
        mod = TruncatedLFNegativeBinomialP(ya, X)
        kw = {"disp": 0, "method": "bfgs", "maxiter": 200}
    elif m == "Poisson":
        mod = Poisson(ya, X)
        kw = {"disp": 0, "method": "newton", "maxiter": 200}
    else:
        mod = Logit(ya, X)
        kw = {"disp": 0, "method": "newton", "maxiter": 200}
    if p.get("cov_type") is not None:
        kw["cov_type"] = p["cov_type"]
    if p.get("use_t") is not None:
        kw["use_t"] = p["use_t"]
    return mod.fit(**kw)


def observed(p):
    import numpy as np

    res = _fit(p)
    ci = np.asarray(res.conf_int(), dtype=float)
    params = np.asarray(res.params, dtype=float)
    bse = np.asarray(res.bse, dtype=float)
    zi = ("ZeroInflatedPoisson", "ZeroInflatedNegativeBinomialP", "ZeroInflatedGeneralizedPoisson")
    idx = 2 if p["model"] in zi else 1
    return float((ci[idx, 1] - params[idx]) / bse[idx])


def expected(p):
    if not p.get("use_t"):
        return NormalDist().inv_cdf(0.975)
    k = 3 if p["model"] == "TruncatedLFNegativeBinomialP" else 2
    return _t_critical(p["n"] - k)


def _t_critical(df):
    lo, hi = 0.0, 10.0
    for _ in range(70):
        mid = (lo + hi) / 2.0
        x = df / (df + mid * mid)
        two_sided_sf = _regularized_beta(df / 2.0, 0.5, x)
        if two_sided_sf > 0.05:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2.0


def _regularized_beta(a, b, x):
    if x <= 0.0:
        return 0.0
    if x >= 1.0:
        return 1.0
    log_beta = math.lgamma(a) + math.lgamma(b) - math.lgamma(a + b)
    front = math.exp(a * math.log(x) + b * math.log1p(-x) - log_beta)
    if x < (a + 1.0) / (a + b + 2.0):
        return front * _beta_continued_fraction(a, b, x) / a
    return 1.0 - front * _beta_continued_fraction(b, a, 1.0 - x) / b


def _beta_continued_fraction(a, b, x):
    tiny = 1e-300
    qab, qap, qam = a + b, a + 1.0, a - 1.0
    c = 1.0
    d = 1.0 - qab * x / qap
    if abs(d) < tiny:
        d = tiny
    d = 1.0 / d
    h = d
    for m in range(1, 201):
        m2 = 2 * m
        aa = m * (b - m) * x / ((qam + m2) * (a + m2))
        d = 1.0 + aa * d
        if abs(d) < tiny:
            d = tiny
        c = 1.0 + aa / c
        if abs(c) < tiny:
            c = tiny
        d = 1.0 / d
        h *= d * c

        aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))
        d = 1.0 + aa * d
        if abs(d) < tiny:
            d = tiny
        c = 1.0 + aa / c
        if abs(c) < tiny:
            c = tiny
        d = 1.0 / d
        delta = d * c
        h *= delta
        if abs(delta - 1.0) < 3e-16:
            break
    return h
