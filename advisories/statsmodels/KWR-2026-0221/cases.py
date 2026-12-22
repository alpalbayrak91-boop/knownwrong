"""NegativeBinomial drops use_t=True under the default nonrobust covariance.

The public confidence interval is divided by its standard error here, exposing
the reference-distribution critical value without requiring a second model fit.
"""
import math
from statistics import NormalDist


def cases():
    return [
        ("explicit nonrobust, use_t=True", True,
         {"cov_type": "nonrobust", "use_t": True, "n": 60}),
        ("default nonrobust, use_t=True", True,
         {"cov_type": None, "use_t": True, "n": 60}),
        ("explicit nonrobust, use_t=True, smaller sample", True,
         {"cov_type": "nonrobust", "use_t": True, "n": 36}),
        ("robust HC0 honors use_t=True", False,
         {"cov_type": "HC0", "use_t": True, "n": 60}),
        ("nonrobust with use_t=False", False,
         {"cov_type": "nonrobust", "use_t": False, "n": 60}),
        ("nonrobust with use_t omitted", False,
         {"cov_type": "nonrobust", "use_t": None, "n": 36}),
    ]


def _data(n):
    # Deterministic overdispersed counts give a full-rank, well-conditioned
    # negative-binomial fit with a finite, nonzero dispersion estimate.
    x = [-1.0 + 2.0 * i / (n - 1) for i in range(n)]
    pattern = (0, 1, 2, 3, 5, 8)
    y = [pattern[i % len(pattern)] for i in range(n)]
    return x, y


def observed(p):
    import numpy as np
    import statsmodels.api as sm

    x, y = _data(p["n"])
    X = sm.add_constant(np.asarray(x, dtype=float))
    model = sm.NegativeBinomial(np.asarray(y, dtype=float), X)
    kwargs = {"disp": 0, "method": "newton", "maxiter": 200}
    if p["cov_type"] is not None:
        kwargs["cov_type"] = p["cov_type"]
    if p["use_t"] is not None:
        kwargs["use_t"] = p["use_t"]
    res = model.fit(**kwargs)

    # A two-sided 95% interval is b +/- critical * bse.  This ratio cancels
    # the coefficient and standard error, leaving only the critical value.
    upper = res.conf_int()[1][1]
    return float((upper - res.params[1]) / res.bse[1])


def expected(p):
    # Documented conf_int rule: "If use_t is True, then the t distribution is
    # used for inference. If use_t is False, then the normal distribution is
    # used for inference."  Student-t inference uses df_resid; this two-column
    # design has df_resid = n - 2.  The default interval has central mass .95.
    if not p["use_t"]:
        return NormalDist().inv_cdf(0.975)
    return _t_critical(p["n"] - 2)


def _t_critical(df):
    # Solve P(|T_df| > t) = .05 by bisection.  The survival probability is
    # I_x(df/2, 1/2), x = df/(df+t^2), where I is regularized incomplete beta.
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
    # Lentz evaluation of the standard incomplete-beta continued fraction.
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
