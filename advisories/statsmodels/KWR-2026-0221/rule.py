import random

AFFECTED = (
    "NegativeBinomial",
    "NegativeBinomialP",
    "GeneralizedPoisson",
    "ZeroInflatedPoisson",
    "ZeroInflatedNegativeBinomialP",
    "ZeroInflatedGeneralizedPoisson",
    "TruncatedLFPoisson",
    "TruncatedLFNegativeBinomialP",
)


def sample(rng: random.Random):
    model = rng.choice([*AFFECTED, "Poisson", "Logit"])
    cov_type = rng.choice([None, "nonrobust", "nonrobust", "HC0", "HC1"])
    use_t = rng.choice([True, True, False, None])
    n = rng.choice([30, 36, 48, 60, 72, 90])
    container = rng.choice(["numpy", "pandas"])
    p = {"model": model, "cov_type": cov_type, "use_t": use_t, "n": n, "container": container}
    if model == "NegativeBinomial":
        p["loglike_method"] = rng.choice(["nb2", "nb1", "geometric"])
    elif model in ("NegativeBinomialP", "GeneralizedPoisson"):
        p["p"] = rng.choice([1, 2])
    return p


def applies(p):
    return (
        p["model"] in AFFECTED
        and p.get("use_t") is True
        and p.get("cov_type") in (None, "nonrobust")
    )


def workaround(p):
    import numpy as np
    import statsmodels.api as sm
    from statsmodels.discrete.count_model import (
        ZeroInflatedGeneralizedPoisson, ZeroInflatedNegativeBinomialP, ZeroInflatedPoisson,
    )
    from statsmodels.discrete.discrete_model import (
        GeneralizedPoisson, Logit, NegativeBinomial, NegativeBinomialP, Poisson,
    )
    from statsmodels.discrete.truncated_model import TruncatedLFNegativeBinomialP, TruncatedLFPoisson

    n = p["n"]
    x = [-1.0 + 2.0 * i / (n - 1) for i in range(n)]
    m = p["model"]
    if m == "Logit":
        y = [1.0 if (i % 3 == 0 or (x[i] > 0.2 and i % 2 == 0)) else 0.0 for i in range(n)]
    elif m in ("TruncatedLFPoisson", "TruncatedLFNegativeBinomialP"):
        pattern = (1, 2, 3, 4, 5, 8)
        y = [float(pattern[i % len(pattern)]) for i in range(n)]
    elif m == "ZeroInflatedNegativeBinomialP":
        pattern = (0, 0, 0, 1, 2, 6)
        y = [float(pattern[i % len(pattern)]) for i in range(n)]
    else:
        pattern = (0, 1, 2, 3, 5, 8)
        y = [float(pattern[i % len(pattern)]) for i in range(n)]
    X = sm.add_constant(np.asarray(x, dtype=float))
    ya = np.asarray(y, dtype=float)
    if p.get("container") == "pandas":
        import pandas as pd

        ya = pd.Series(ya, name="y")
        X = pd.DataFrame(X, columns=["const", "x"])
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
    res = mod.fit(**kw)
    zi = ("ZeroInflatedPoisson", "ZeroInflatedNegativeBinomialP", "ZeroInflatedGeneralizedPoisson")
    idx = 2 if m in zi else 1
    rvec = np.zeros(len(res.params))
    rvec[idx] = 1.0
    tt = res.t_test(rvec, use_t=True)
    return float((np.asarray(tt.conf_int(), dtype=float)[0, 1] - float(np.asarray(tt.effect).ravel()[0]))
                 / float(np.asarray(tt.sd).ravel()[0]))
