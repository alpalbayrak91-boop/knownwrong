"""Old LassoLarsIC uses var(y) as the noise variance in AIC/BIC."""
import math


def cases():
    x6 = [[float(v)] for v in range(6)]
    y_shift = [5.0, 8.0, 11.0, 14.0, 17.0, 20.0]
    y_noisy = [6.0, 7.0, 11.0, 14.0, 16.0, 21.0]

    # Orthogonal centered 2-feature matrix with unequal column scales (1 vs 100) for normalize=True
    x2 = [[-3.0, 150.0], [-2.0, 0.0], [-1.0, -100.0], [0.0, -100.0], [1.0, -100.0], [2.0, 0.0], [3.0, 150.0]]
    y2 = [12.0, 5.2, 4.1, 6.0, 8.2, 13.1, 19.8]

    near_x = [[0.0], [0.0], [2.0], [2.0]]
    near_y = [0.0, -2.0, 0.0, 2.0]

    return [
        ("AIC, shifted response, no intercept", True,
         {"X": x6, "y": y_shift, "criterion": "aic", "fit_intercept": False, "normalize": False}),
        ("BIC, shifted response, no intercept", True,
         {"X": x6, "y": y_shift, "criterion": "bic", "fit_intercept": False, "normalize": False}),
        ("AIC, noisy response, intercept fitted", True,
         {"X": x6, "y": y_noisy, "criterion": "aic", "fit_intercept": True, "normalize": False}),
        ("AIC, 2 features with normalize=True and positive=True", True,
         {"X": x2, "y": y2, "criterion": "aic", "fit_intercept": True, "normalize": True, "positive": True}),
        ("near miss: AIC, equal variance estimates, no intercept", False,
         {"X": near_x, "y": near_y, "criterion": "aic", "fit_intercept": False, "normalize": False}),
        ("near miss: BIC, equal variance estimates, no intercept", False,
         {"X": near_x, "y": near_y, "criterion": "bic", "fit_intercept": False, "normalize": False}),
        ("near miss: BIC, equal variance estimates, intercept fitted", False,
         {"X": near_x, "y": near_y, "criterion": "bic", "fit_intercept": True, "normalize": False}),
    ]


def observed(p):
    from sklearn.linear_model import LassoLarsIC

    X_copy = [row[:] for row in p["X"]]
    model = LassoLarsIC(
        criterion=p["criterion"],
        fit_intercept=p["fit_intercept"],
        copy_X=p.get("copy_X", True),
        positive=p.get("positive", False),
    )
    if "normalize" in model.get_params():
        model.set_params(normalize=p.get("normalize", False))
    model.fit(X_copy, p["y"])
    diff = float(model.criterion_[-1] - model.criterion_[0])
    coefs = [float(model.coef_)] if not hasattr(model.coef_, "__len__") else [float(c) for c in model.coef_]
    return [diff, coefs, float(model.intercept_)]


def _orthogonal_lars_expected(p):
    X = p["X"]
    y = p["y"]
    n = len(y)
    d = len(X[0])
    fi = p["fit_intercept"]
    norm_flag = bool(fi and p.get("normalize", False))
    positive = p.get("positive", False)

    if fi:
        xm = [sum(X[i][j] for i in range(n)) / n for j in range(d)]
        ym = sum(y) / n
        Xc = [[X[i][j] - xm[j] for j in range(d)] for i in range(n)]
        yc = [y[i] - ym for i in range(n)]
    else:
        xm = [0.0] * d
        ym = 0.0
        Xc = [row[:] for row in X]
        yc = list(y)

    sxx = [sum(Xc[i][j] ** 2 for i in range(n)) for j in range(d)]
    norms = [math.sqrt(v) if (norm_flag and v > 0.0) else 1.0 for v in sxx]
    Xl = [[Xc[i][j] / norms[j] for j in range(d)] for i in range(n)]
    sxx_l = [sum(Xl[i][j] ** 2 for i in range(n)) for j in range(d)]
    sxy_l = [sum(Xl[i][j] * yc[i] for i in range(n)) for j in range(d)]

    # Columns of Xc (and therefore Xl) are mutually orthogonal in all sampled payloads:
    # OLS/NNLS on Xl decouples column-wise, and LARS knots occur at exact |corr_j| thresholds.
    ols_l = [(max(0.0, sxy_l[j]) / sxx_l[j]) if positive else (sxy_l[j] / sxx_l[j]) for j in range(d)]
    rss_full = sum((yc[i] - sum(Xl[i][j] * ols_l[j] for j in range(d))) ** 2 for i in range(n))
    s2 = rss_full / (n - d - int(fi))

    # Build LARS path knots for orthogonal columns (d == 1 or d == 2 with equal unit norms under normalize=True,
    # or general orthogonal columns where correlation drops linearly as lambda*(1/sxx_l)).
    active_corrs = []
    for j in range(d):
        c = sxy_l[j]
        if (positive and c <= 1e-15) or (not positive and abs(c) <= 1e-15):
            continue
        active_corrs.append((abs(c), j))
    active_corrs.sort(reverse=True)

    knots = [[0.0] * d]
    if len(active_corrs) == 1:
        _, j0 = active_corrs[0]
        b = [0.0] * d
        b[j0] = ols_l[j0]
        knots.append(b)
    elif len(active_corrs) == 2:
        (c0, j0), (c1, j1) = active_corrs
        if c0 > c1 + 1e-12:
            b1 = [0.0] * d
            sign0 = 1.0 if sxy_l[j0] > 0 else -1.0
            b1[j0] = sign0 * (c0 - c1) / sxx_l[j0]
            knots.append(b1)
        b2 = [0.0] * d
        b2[j0] = ols_l[j0]
        b2[j1] = ols_l[j1]
        knots.append(b2)

    K = 2.0 if p["criterion"] == "aic" else math.log(n)
    crits = []
    for b in knots:
        rss = sum((yc[i] - sum(Xl[i][j] * b[j] for j in range(d))) ** 2 for i in range(n))
        df = sum(1 for v in b if abs(v) > 1e-15)
        crits.append(n * math.log(2.0 * math.pi * s2) + rss / s2 + K * df)
    best = min(range(len(crits)), key=lambda idx: crits[idx])
    coef = [knots[best][j] / norms[j] for j in range(d)]
    ic = ym - sum(xm[j] * coef[j] for j in range(d)) if fi else 0.0
    return [crits[-1] - crits[0], coef, ic]


def expected(p):
    return _orthogonal_lars_expected(p)


def same(a, b):
    if not isinstance(a, list) or not isinstance(b, list) or len(a) != 3 or len(b) != 3:
        return False
    if abs(b[0]) <= 1e-7:
        return len(a[1]) == len(b[1]) and abs(a[0] - b[0]) <= 1e-7
    if abs(a[0] - b[0]) > 1e-7 * max(1.0, abs(a[0]), abs(b[0])):
        return False
    if len(a[1]) != len(b[1]):
        return False
    if any(abs(x - y) > 1e-6 * max(1.0, abs(x), abs(y)) for x, y in zip(a[1], b[1])):
        return False
    return abs(a[2] - b[2]) <= 1e-6 * max(1.0, abs(a[2]), abs(b[2]))
