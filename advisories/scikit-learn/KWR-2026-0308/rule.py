import math
import random


def _variance_stats(p):
    x = [row[0] for row in p["X"]]
    y = p["y"]
    n = len(y)
    mean_y = sum(y) / n
    var_y = sum((v - mean_y) ** 2 for v in y) / n
    if p["fit_intercept"]:
        mean_x = sum(x) / n
        xc = [v - mean_x for v in x]
        yc = [v - mean_y for v in y]
        sxx = sum(v * v for v in xc)
        sxy = sum(xc[i] * yc[i] for i in range(n))
        slope = sxy / sxx
        intercept = mean_y - slope * mean_x
        rss = sum((y[i] - intercept - slope * x[i]) ** 2 for i in range(n))
        q = 2
    else:
        sxx = sum(v * v for v in x)
        sxy = sum(x[i] * y[i] for i in range(n))
        slope = sxy / sxx
        rss = sum((y[i] - slope * x[i]) ** 2 for i in range(n))
        q = 1
    return var_y, rss / (n - q)


def sample(rng: random.Random):
    criterion = rng.choice(["aic", "bic"])
    fit_intercept = rng.choice([True, False])
    normalize = rng.choice([False, True])
    copy_X = rng.choice([True, False])
    positive = rng.choice([False, True])
    n = rng.randint(4, 10)
    if rng.random() < 0.5:
        xs = [float(i + 1) + rng.uniform(-0.2, 0.2) for i in range(n)]
        slope = rng.uniform(1.0, 3.5) if positive else rng.choice([-2.5, -1.2, 1.5, 3.0]) * rng.uniform(0.7, 1.3)
        intercept = rng.uniform(-5.0, 5.0)
        ys = [intercept + slope * x + rng.gauss(0.0, 0.8) for x in xs]
    else:
        raw = [float(i) - (n - 1) / 2.0 for i in range(n)]
        norm1 = math.sqrt(sum(v * v for v in raw))
        u1 = [v / norm1 for v in raw]
        raw2 = [(-1.0) ** i + rng.uniform(-0.3, 0.3) for i in range(n)]
        m2 = sum(raw2) / n
        raw2 = [v - m2 for v in raw2]
        dot = sum(raw2[i] * u1[i] for i in range(n))
        raw2 = [raw2[i] - dot * u1[i] for i in range(n)]
        norm2 = math.sqrt(sum(v * v for v in raw2))
        u2 = [v / norm2 for v in raw2]

        q = 2 if fit_intercept else 1
        b = rng.uniform(0.5, 3.0) * rng.choice([-1.0, 1.0])
        sign_a = 1.0 if positive else rng.choice([-1.0, 1.0])
        a = abs(b) * math.sqrt(q / (n - q)) * sign_a
        c = rng.uniform(-5.0, 5.0) if fit_intercept else 0.0
        xs = [u1[i] for i in range(n)]
        ys = [a * u1[i] + b * u2[i] + c for i in range(n)]

    return {
        "X": [[x] for x in xs],
        "y": ys,
        "criterion": criterion,
        "fit_intercept": fit_intercept,
        "normalize": normalize,
        "copy_X": copy_X,
        "positive": positive,
    }


def applies(p):
    var_y, s2_ols = _variance_stats(p)
    scale = max(1.0, abs(var_y), abs(s2_ols))
    return abs(var_y - s2_ols) > 1e-8 * scale


def workaround(p):
    import numpy as np
    from sklearn.linear_model import LassoLars

    X = np.asarray(p["X"], dtype=float)
    y = np.asarray(p["y"], dtype=float)
    n, d = X.shape
    fi = p["fit_intercept"]
    Xc = X - X.mean(axis=0) if fi else X.copy()
    yc = y - y.mean() if fi else y.copy()
    if fi and p.get("normalize", False):
        norms = np.linalg.norm(Xc, axis=0)
        norms[norms == 0.0] = 1.0
        X_lars = Xc / norms
    else:
        X_lars = Xc
    model = LassoLars(alpha=0.0, fit_intercept=False, copy_X=True, positive=p.get("positive", False))
    if "normalize" in model.get_params():
        model.set_params(normalize=False)
    model.fit(X_lars, yc)
    coef_full, _, _, _ = np.linalg.lstsq(X_lars, yc, rcond=None)
    rss_full = float(np.sum((yc - X_lars @ coef_full) ** 2))
    noise_var = rss_full / (n - d - int(fi))
    residuals = yc[:, None] - X_lars @ model.coef_path_
    rss = np.sum(residuals ** 2, axis=0)
    df = np.sum(np.abs(model.coef_path_) > np.finfo(float).eps, axis=0)
    K = 2.0 if p["criterion"] == "aic" else math.log(n)
    crit = n * math.log(2.0 * math.pi * noise_var) + rss / noise_var + K * df
    return float(crit[-1] - crit[0])
