import math
import random


def _stats(p):
    x = [row[0] for row in p["X"]]
    y = p["y"]
    n = len(y)
    positive = p.get("positive", False)
    mean_y = sum(y) / n
    var_y = sum((v - mean_y) ** 2 for v in y) / n
    if p["fit_intercept"]:
        mean_x = sum(x) / n
        xc = [v - mean_x for v in x]
        yc = [v - mean_y for v in y]
        q = 2
    else:
        xc = x[:]
        yc = y[:]
        q = 1
    sxx = sum(v * v for v in xc)
    sxy = sum(xc[i] * yc[i] for i in range(n))
    slope = (max(0.0, sxy) / sxx) if positive else (sxy / sxx)
    rss = sum((yc[i] - slope * xc[i]) ** 2 for i in range(n))
    return var_y, rss / (n - q), slope


def sample(rng: random.Random):
    criterion = rng.choice(["aic", "bic"])
    fit_intercept = rng.choice([True, False])
    normalize = rng.choice([False, True]) if fit_intercept else False
    copy_X = rng.choice([True, False])
    mode = rng.choice(["signal", "signal", "equal_var", "zero_corr", "positive_neg_slope"])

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
    var_y, s2_ols, slope = _stats(p)
    if abs(slope) <= 1e-12:
        return False
    scale = max(1.0, abs(var_y), abs(s2_ols))
    return abs(var_y - s2_ols) > 1e-8 * scale


def workaround(p):
    import numpy as np
    from sklearn.linear_model import LassoLars, LinearRegression

    X = np.asarray(p["X"], dtype=float)
    y = np.asarray(p["y"], dtype=float)
    n, d = X.shape
    fi = p["fit_intercept"]
    pos = p.get("positive", False)
    Xc = X - X.mean(axis=0) if fi else X.copy()
    yc = y - y.mean() if fi else y.copy()
    if fi and p.get("normalize", False):
        norms = np.linalg.norm(Xc, axis=0)
        norms[norms == 0.0] = 1.0
        X_lars = Xc / norms
    else:
        X_lars = Xc
    model = LassoLars(alpha=0.0, fit_intercept=False, copy_X=True, positive=pos)
    if "normalize" in model.get_params():
        model.set_params(normalize=False)
    model.fit(X_lars, yc)
    ols = LinearRegression(fit_intercept=False, positive=pos).fit(X_lars, yc)
    rss_full = float(np.sum((yc - ols.predict(X_lars)) ** 2))
    noise_var = rss_full / (n - d - int(fi))
    residuals = yc[:, None] - X_lars @ model.coef_path_
    rss = np.sum(residuals ** 2, axis=0)
    df = np.sum(np.abs(model.coef_path_) > np.finfo(float).eps, axis=0)
    K = 2.0 if p["criterion"] == "aic" else math.log(n)
    crit = n * math.log(2.0 * math.pi * noise_var) + rss / noise_var + K * df
    return float(crit[-1] - crit[0])
