import random


def _orth_data(coeffs, multi=False, repeat=1):
    base_X = [
        [1.0, 0.0, 0.0], [-1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0], [0.0, -1.0, 0.0],
        [0.0, 0.0, 1.0], [0.0, 0.0, -1.0],
    ]
    base_y = []
    for c in coeffs:
        if multi:
            base_y.extend([[float(c), 0.0], [-float(c), 0.0]])
        else:
            base_y.extend([float(c), -float(c)])
    return base_X * repeat, base_y * repeat


def sample(rng: random.Random):
    model = rng.choice([
        "elastic_net", "elastic_net", "elastic_net_cv",
        "multitask_elastic_net", "multitask_elastic_net_cv",
        "lasso", "lasso_cv", "linear_regression",
    ])
    multi = model in ("multitask_elastic_net", "multitask_elastic_net_cv")
    rep = 2 if model.endswith("_cv") else rng.choice([1, 2])
    alpha = rng.choice([0.5, 1.0, 1.5])
    profile = rng.choice(["skewed", "skewed", "one_active", "two_above_mean", "all_zero"])
    if profile == "skewed":
        coeffs = [
            round(3.0 * alpha + rng.uniform(9.0, 18.0), 2),
            round(3.0 * alpha + rng.uniform(0.6, 2.0), 2),
            round(3.0 * alpha + rng.uniform(0.1, 0.8), 2),
        ]
    elif profile == "one_active":
        coeffs = [
            round(3.0 * alpha + rng.uniform(4.0, 12.0), 2),
            round(rng.uniform(0.2, 2.4 * alpha), 2),
            round(rng.uniform(0.1, 2.0 * alpha), 2),
        ]
    elif profile == "two_above_mean":
        hi = round(3.0 * alpha + rng.uniform(6.0, 10.0), 2)
        mid = round(hi - rng.uniform(0.4, 1.2), 2)
        coeffs = [hi, mid, round(rng.uniform(0.1, 2.0 * alpha), 2)]
    else:
        if model == "linear_regression":
            coeffs = [4.0, 2.2, 1.0]
        else:
            coeffs = [round(rng.uniform(0.1, 2.2 * alpha), 2) for _ in range(3)]

    X, y = _orth_data(coeffs, multi=multi, repeat=rep)
    enet_models = ("elastic_net", "elastic_net_cv", "multitask_elastic_net", "multitask_elastic_net_cv")
    if model in enet_models:
        l1_ratio = rng.choice([1.0, 1.0, 1, 0.999999, 0.99999, 0.9999, 0.99, 0.5])
    else:
        l1_ratio = None
    threshold = rng.choice([None, None, None, None, 1e-5, 0.25, "mean", "median"])
    prefit = rng.choice([False, True])
    fn = rng.choice(["get_support", "transform"]) if prefit else rng.choice(["fit", "fit_transform", "transform", "get_support"])

    return {
        "model": model,
        "X": X,
        "y": y,
        "l1_ratio": l1_ratio,
        "alpha": alpha,
        "threshold": threshold,
        "prefit": prefit,
        "fn": fn,
    }


def applies(p):
    if p["threshold"] is not None:
        return False
    if p["model"] not in ("elastic_net", "elastic_net_cv", "multitask_elastic_net", "multitask_elastic_net_cv"):
        return False
    return abs(float(p["l1_ratio"]) - 1.0) <= 1e-8 + 1e-5


def workaround(p):
    from sklearn.feature_selection import SelectFromModel
    from sklearn.linear_model import (
        ElasticNet, ElasticNetCV, Lasso, LassoCV,
        LinearRegression, MultiTaskElasticNet, MultiTaskElasticNetCV,
    )

    m = p["model"]
    a = p["alpha"]
    r = p["l1_ratio"]
    if m == "elastic_net":
        est = ElasticNet(alpha=a, fit_intercept=False, l1_ratio=r, max_iter=10000, tol=1e-12)
    elif m == "elastic_net_cv":
        est = ElasticNetCV(alphas=[a], fit_intercept=False, l1_ratio=r, cv=2, max_iter=10000, tol=1e-12)
    elif m == "multitask_elastic_net":
        est = MultiTaskElasticNet(alpha=a, fit_intercept=False, l1_ratio=r, max_iter=10000, tol=1e-12)
    elif m == "multitask_elastic_net_cv":
        est = MultiTaskElasticNetCV(alphas=[a], fit_intercept=False, l1_ratio=r, cv=2, max_iter=10000, tol=1e-12)
    elif m == "lasso":
        est = Lasso(alpha=a, fit_intercept=False, max_iter=10000, tol=1e-12)
    elif m == "lasso_cv":
        est = LassoCV(alphas=[a], fit_intercept=False, cv=2, max_iter=10000, tol=1e-12)
    else:
        est = LinearRegression(fit_intercept=False)

    fn = p["fn"]
    if p["prefit"]:
        est.fit(p["X"], p["y"])
        sel = SelectFromModel(est, threshold=1e-5, prefit=True)
    else:
        sel = SelectFromModel(est, threshold=1e-5, prefit=False)
        if fn == "fit_transform":
            return int(sel.fit_transform(p["X"], p["y"]).shape[1])
        sel.fit(p["X"], p["y"])

    if fn == "get_support":
        return [bool(v) for v in sel.get_support().tolist()]
    if fn in ("transform", "fit_transform"):
        return int(sel.transform(p["X"]).shape[1])
    return float(sel.threshold_)
