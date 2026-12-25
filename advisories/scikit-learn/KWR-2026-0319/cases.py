"""SelectFromModel used the mean importance threshold for pure-L1 ElasticNet* estimators."""
import math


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


def cases():
    X1, y1 = _orth_data([12.0, 5.0, 1.0])
    X2, y2 = _orth_data([16.0, 5.0, 1.0], multi=True)
    X3, y3 = _orth_data([20.0, 4.5, 1.0], repeat=2)
    return [
        ("ElasticNet l1_ratio=1.0, fit threshold_", True,
         {"model": "elastic_net", "X": X1, "y": y1, "l1_ratio": 1.0, "alpha": 1.0,
          "threshold": None, "prefit": False, "fn": "fit"}),
        ("MultiTaskElasticNet l1_ratio=1 (int), prefit=True, get_support", True,
         {"model": "multitask_elastic_net", "X": X2, "y": y2, "l1_ratio": 1, "alpha": 1.0,
          "threshold": None, "prefit": True, "fn": "get_support"}),
        ("ElasticNetCV l1_ratio=0.99999 (within np.isclose), fit_transform", True,
         {"model": "elastic_net_cv", "X": X3, "y": y3, "l1_ratio": 0.99999, "alpha": 0.5,
          "threshold": None, "prefit": False, "fn": "fit_transform"}),
        ("ElasticNet l1_ratio=0.9999 (outside np.isclose) keeps mean", False,
         {"model": "elastic_net", "X": X1, "y": y1, "l1_ratio": 0.9999, "alpha": 1.0,
          "threshold": None, "prefit": False, "fn": "fit"}),
        ("ElasticNetCV mixed L1/L2 keeps mean", False,
         {"model": "elastic_net_cv", "X": X3, "y": y3, "l1_ratio": 0.5, "alpha": 1.0,
          "threshold": None, "prefit": False, "fn": "fit"}),
        ("LinearRegression default is mean", False,
         {"model": "linear_regression", "X": X1, "y": y1, "l1_ratio": None, "alpha": 1.0,
          "threshold": None, "prefit": False, "fn": "fit"}),
        ("ElasticNet explicit threshold=0.25", False,
         {"model": "elastic_net", "X": X1, "y": y1, "l1_ratio": 1.0, "alpha": 1.0,
          "threshold": 0.25, "prefit": False, "fn": "fit"}),
    ]


def _make_est(p):
    from sklearn.linear_model import (
        ElasticNet, ElasticNetCV, Lasso, LassoCV,
        LinearRegression, MultiTaskElasticNet, MultiTaskElasticNetCV,
    )
    m = p["model"]
    a = p["alpha"]
    r = p["l1_ratio"]
    if m == "elastic_net":
        return ElasticNet(alpha=a, fit_intercept=False, l1_ratio=r, max_iter=10000, tol=1e-12)
    if m == "elastic_net_cv":
        return ElasticNetCV(alphas=[a], fit_intercept=False, l1_ratio=r, cv=2, max_iter=10000, tol=1e-12)
    if m == "multitask_elastic_net":
        return MultiTaskElasticNet(alpha=a, fit_intercept=False, l1_ratio=r, max_iter=10000, tol=1e-12)
    if m == "multitask_elastic_net_cv":
        return MultiTaskElasticNetCV(alphas=[a], fit_intercept=False, l1_ratio=r, cv=2, max_iter=10000, tol=1e-12)
    if m == "lasso":
        return Lasso(alpha=a, fit_intercept=False, max_iter=10000, tol=1e-12)
    if m == "lasso_cv":
        return LassoCV(alphas=[a], fit_intercept=False, cv=2, max_iter=10000, tol=1e-12)
    return LinearRegression(fit_intercept=False)


def observed(p):
    from sklearn.feature_selection import SelectFromModel

    est = _make_est(p)
    fn = p["fn"]
    if p["prefit"]:
        est.fit(p["X"], p["y"])
        sel = SelectFromModel(est, threshold=p["threshold"], prefit=True)
    else:
        sel = SelectFromModel(est, threshold=p["threshold"], prefit=False)
        if fn == "fit_transform":
            return int(sel.fit_transform(p["X"], p["y"]).shape[1])
        sel.fit(p["X"], p["y"])

    if fn == "get_support":
        return [bool(v) for v in sel.get_support().tolist()]
    if fn in ("transform", "fit_transform"):
        return int(sel.transform(p["X"]).shape[1])
    return float(sel.threshold_)


def expected(p):
    X, y = p["X"], p["y"]
    m = p["model"]
    alpha = p["alpha"]
    multi = m in ("multitask_elastic_net", "multitask_elastic_net_cv")
    ols = []
    for col in range(len(X[0])):
        den = sum(r[col] ** 2 for r in X)
        num = sum(r[col] * (val[0] if multi else val) for r, val in zip(X, y))
        ols.append(num / den)

    if m == "linear_regression":
        imps = [abs(c) for c in ols]
    elif m in ("lasso", "lasso_cv"):
        imps = [max(0.0, abs(c) - 3.0 * alpha) for c in ols]
    else:
        r = float(p["l1_ratio"])
        imps = [max(0.0, abs(c) - 3.0 * alpha * r) / (1.0 + 3.0 * alpha * (1.0 - r)) for c in ols]

    enet_models = ("elastic_net", "elastic_net_cv", "multitask_elastic_net", "multitask_elastic_net_cv")
    thr = p["threshold"]
    if thr is None:
        if m in ("lasso", "lasso_cv") or (
            m in enet_models and (abs(float(p["l1_ratio"]) - 1.0) <= 1e-8 + 1e-5)
        ):
            t_val = 1e-5
        else:
            t_val = sum(imps) / len(imps)
    elif thr == "mean":
        t_val = sum(imps) / len(imps)
    elif thr == "median":
        s = sorted(imps)
        t_val = s[1]
    else:
        t_val = float(thr)

    mask = [imp >= t_val for imp in imps]
    fn = p["fn"]
    if fn == "get_support":
        return mask
    if fn in ("transform", "fit_transform"):
        return sum(mask)
    return t_val


def same(a, b):
    if isinstance(a, float) and isinstance(b, float):
        # Tight relative tolerance without a 1e-5 floor so threshold_=0.0 never matches 1e-5
        return abs(a - b) <= 1e-6 * max(1e-5, abs(a), abs(b))
    return a == b
