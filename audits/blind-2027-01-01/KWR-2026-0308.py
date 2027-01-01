def applies(p):
    X = p['X']
    y = p['y']
    n = len(X)
    d = len(X[0]) if n > 0 else 0
    fi = bool(p['fit_intercept'])
    pos = bool(p.get('positive', False))
    if n <= d + int(fi):
        return False
    ym = sum(y) / n
    var_y = sum((yi - ym) ** 2 for yi in y) / n
    if fi:
        xm = [sum(X[i][j] for i in range(n)) / n for j in range(d)]
        Xc = [[float(X[i][j]) - xm[j] for j in range(d)] for i in range(n)]
        yc = [float(y[i]) - ym for i in range(n)]
    else:
        Xc = [[float(X[i][j]) for j in range(d)] for i in range(n)]
        yc = [float(y[i]) for i in range(n)]
    slopes = []
    for j in range(d):
        sxx = sum(Xc[i][j] * Xc[i][j] for i in range(n))
        sxy = sum(Xc[i][j] * yc[i] for i in range(n))
        if sxx == 0.0:
            slopes.append(0.0)
        elif pos:
            slopes.append(max(0.0, sxy) / sxx)
        else:
            slopes.append(sxy / sxx)
    if not any(abs(s) > 1e-12 for s in slopes):
        return False
    rss = sum((yc[i] - sum(Xc[i][j] * slopes[j] for j in range(d))) ** 2 for i in range(n))
    s2 = rss / (n - d - int(fi))
    return abs(var_y - s2) > 1e-8 * max(1.0, abs(var_y), abs(s2))


def workaround(p):
    import math
    import numpy as np
    from scipy.optimize import nnls
    from sklearn.linear_model import LassoLars

    X = np.asarray(p['X'], dtype=float)
    y = np.asarray(p['y'], dtype=float)
    n, d = X.shape
    fi = bool(p['fit_intercept'])
    normalize = bool(p.get('normalize', False))
    positive = bool(p.get('positive', False))
    if fi:
        xm = X.mean(axis=0)
        ym = float(y.mean())
        Xc = X - xm
        yc = y - ym
    else:
        xm = np.zeros(d, dtype=float)
        ym = 0.0
        Xc = X.copy()
        yc = y.copy()
    if normalize:
        norms = np.linalg.norm(Xc, axis=0)
        norms_safe = np.where(norms == 0.0, 1.0, norms)
        Xn = Xc / norms_safe
    else:
        norms_safe = np.ones(d, dtype=float)
        Xn = Xc
    model = LassoLars(alpha=0.0, fit_intercept=False, positive=positive)
    if 'normalize' in model.get_params():
        model.set_params(normalize=False)
    model.fit(Xn, yc)
    if positive:
        coef_full, _ = nnls(Xn, yc)
    else:
        coef_full, _, _, _ = np.linalg.lstsq(Xn, yc, rcond=None)
    rss_full = float(np.sum((yc - Xn @ coef_full) ** 2))
    s2 = rss_full / (n - d - int(fi))
    coef_path = model.coef_path_
    residuals = yc[:, None] - Xn @ coef_path
    rss = np.sum(residuals ** 2, axis=0)
    df = np.sum(np.abs(coef_path) > np.finfo(float).eps, axis=0)
    K = 2.0 if p['criterion'] == 'aic' else math.log(n)
    criterion = n * math.log(2.0 * math.pi * s2) + rss / s2 + K * df
    best = int(np.argmin(criterion))
    coef = coef_path[:, best] / norms_safe
    intercept = float(ym - xm @ coef) if fi else 0.0
    diff = float(criterion[-1] - criterion[0])
    return [diff, [float(c) for c in coef], intercept]
