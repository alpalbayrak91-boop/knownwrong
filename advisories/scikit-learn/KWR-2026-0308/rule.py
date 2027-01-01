import math
import random


def _stats(p):
    X = p["X"]
    y = p["y"]
    n = len(y)
    d = len(X[0])
    fi = p["fit_intercept"]
    positive = p.get("positive", False)
    mean_y = sum(y) / n
    var_y = sum((v - mean_y) ** 2 for v in y) / n
    if fi:
        xm = [sum(X[i][j] for i in range(n)) / n for j in range(d)]
        Xc = [[X[i][j] - xm[j] for j in range(d)] for i in range(n)]
        yc = [v - mean_y for v in y]
    else:
        Xc = [row[:] for row in X]
        yc = y[:]
    sxx = [sum(Xc[i][j] ** 2 for i in range(n)) for j in range(d)]
    sxy = [sum(Xc[i][j] * yc[i] for i in range(n)) for j in range(d)]
    slopes = [(max(0.0, sxy[j]) / sxx[j]) if positive else (sxy[j] / sxx[j]) for j in range(d)]
    rss = sum((yc[i] - sum(Xc[i][j] * slopes[j] for j in range(d))) ** 2 for i in range(n))
    return var_y, rss / (n - d - int(fi)), slopes


def sample(rng: random.Random):
    criterion = rng.choice(["aic", "bic"])
    fit_intercept = rng.choice([True, False])
    normalize = rng.choice([False, True]) if fit_intercept else False
    copy_X = rng.choice([True, False])
    mode = rng.choice(["signal_1d", "signal_2d_norm", "equal_var", "zero_corr", "positive_neg_slope"])

    if mode == "equal_var":
        positive = rng.choice([False, True])
        n = rng.randint(5, 10)
        raw = [float(i) - (n - 1) / 2.0 for i in range(n)]
        norm1 = math.sqrt(sum(v * v for v in raw))
        u1 = [v / norm1 for v in raw]
        raw2 = [(-1.0) ** i + rng.uniform(-0.25, 0.25) for i in range(n)]
        m2 = sum(raw2) / n
        raw2 = [v - m2 for v in raw2]
        dot = sum(raw2[i] * u1[i] for i in range(n))
        raw2 = [raw2[i] - dot * u1[i] for i in range(n)]
        norm2 = math.sqrt(sum(v * v for v in raw2))
        u2 = [v / norm2 for v in raw2]
        q = 2 if fit_intercept else 1
        b = rng.uniform(0.6, 3.0) * rng.choice([-1.0, 1.0])
        sign_a = 1.0 if positive else rng.choice([-1.0, 1.0])
        a = abs(b) * math.sqrt(q / (n - q)) * sign_a
        c = rng.uniform(-5.0, 5.0) if fit_intercept else 0.0
        X = [[u1[i]] for i in range(n)]
        y = [a * u1[i] + b * u2[i] + c for i in range(n)]
    elif mode == "zero_corr":
        positive = rng.choice([False, True])
        X = [[-2.0], [-1.0], [0.0], [0.0], [1.0], [2.0]]
        s = round(rng.uniform(1.0, 4.0), 3)
        shift = round(rng.uniform(2.0, 8.0), 3) if fit_intercept else 0.0
        y = [shift + s, shift - 2.0 * s, shift + 0.5 * s, shift - 0.5 * s, shift + 2.0 * s, shift - s]
    elif mode == "positive_neg_slope":
        positive = True
        n = rng.randint(5, 10)
        X = [[float(i + 1) * rng.choice([0.5, 1.0, 2.0])] for i in range(n)]
        slope = -rng.uniform(1.2, 4.0)
        ic = rng.uniform(-4.0, 8.0) if fit_intercept else 0.0
        y = [round(ic + slope * X[i][0] + ((-1) ** i) * 0.4, 4) for i in range(n)]
    elif mode == "signal_2d_norm":
        positive = rng.choice([False, True])
        fit_intercept = True
        normalize = rng.choice([True, True, False])
        t = [-3.0, -2.0, -1.0, 0.0, 1.0, 2.0, 3.0]
        # Quadratic orthogonal polynomial t^2 - 4 has zero mean and zero dot product with t
        q2 = [v * v - 4.0 for v in t]
        scale1 = rng.choice([1.0, 2.0])
        scale2 = rng.choice([20.0, 50.0, 100.0])
        shift1 = rng.choice([-3.0, 0.0, 5.0])
        shift2 = rng.choice([10.0, 50.0])
        X = [[shift1 + scale1 * t[i], shift2 + scale2 * q2[i]] for i in range(7)]
        b1 = rng.uniform(1.5, 4.0) if positive else rng.choice([-3.0, 2.2, 3.5])
        b2 = rng.uniform(0.05, 0.2) if positive else rng.choice([-0.15, 0.08, 0.18])
        ic = rng.uniform(-4.0, 8.0)
        noise_amp = rng.choice([0.2, 0.5, 1.0])
        y = [round(ic + b1 * scale1 * t[i] + b2 * scale2 * q2[i] + noise_amp * ((-1) ** i), 4) for i in range(7)]
    else:
        positive = rng.choice([False, True])
        n = rng.randint(5, 12)
        step = rng.choice([0.5, 1.0, 2.0])
        x0 = rng.choice([-2.0, 0.0, 3.0])
        X = [[x0 + i * step] for i in range(n)]
        slope = rng.uniform(1.0, 4.0) if positive else rng.choice([-3.5, -1.2, 1.1, 3.2])
        ic = rng.uniform(-6.0, 8.0)
        noise_amp = rng.choice([0.3, 0.8, 1.8])
        y = [round(ic + slope * X[i][0] + noise_amp * math.sin(i * 1.9 + 0.4), 4) for i in range(n)]

    return {
        "X": X,
        "y": y,
        "criterion": criterion,
        "fit_intercept": fit_intercept,
        "normalize": normalize,
        "copy_X": copy_X,
        "positive": positive,
    }


def applies(p):
    var_y, s2_ols, slopes = _stats(p)
    if all(abs(s) <= 1e-12 for s in slopes):
        return False
    scale = max(1.0, abs(var_y), abs(s2_ols))
    return abs(var_y - s2_ols) > 1e-8 * scale


def workaround(p):
    import numpy as np
    from scipy.optimize import nnls
    from sklearn.linear_model import LassoLars

    X = np.asarray(p["X"], dtype=float)
    y = np.asarray(p["y"], dtype=float)
    n, d = X.shape
    fi = p["fit_intercept"]
    pos = p.get("positive", False)
    xm = X.mean(axis=0) if fi else np.zeros(d)
    ym = float(y.mean()) if fi else 0.0
    Xc = X - xm if fi else X.copy()
    yc = y - ym if fi else y.copy()
    if fi and p.get("normalize", False):
        norms = np.linalg.norm(Xc, axis=0)
        norms[norms == 0.0] = 1.0
        X_lars = Xc / norms
    else:
        norms = np.ones(d)
        X_lars = Xc
    model = LassoLars(alpha=0.0, fit_intercept=False, copy_X=True, positive=pos)
    if "normalize" in model.get_params():
        model.set_params(normalize=False)
    model.fit(X_lars, yc)
    beta_ols = nnls(X_lars, yc)[0] if pos else np.linalg.lstsq(X_lars, yc, rcond=None)[0]
    rss_full = float(np.sum((yc - X_lars @ beta_ols) ** 2))
    noise_var = rss_full / (n - d - int(fi))
    residuals = yc[:, None] - X_lars @ model.coef_path_
    rss = np.sum(residuals ** 2, axis=0)
    df = np.sum(np.abs(model.coef_path_) > np.finfo(float).eps, axis=0)
    K = 2.0 if p["criterion"] == "aic" else math.log(n)
    crit = n * math.log(2.0 * math.pi * noise_var) + rss / noise_var + K * df
    best = int(np.argmin(crit))
    coef = model.coef_path_[:, best] / norms
    ic = float(ym - xm @ coef) if fi else 0.0
    return [float(crit[-1] - crit[0]), [float(c) for c in coef], ic]
