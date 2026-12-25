import random


def sample(rng: random.Random):
    model = rng.choice(["bayes", "ard"])
    fi = rng.choice([True, True, False])
    dtype = rng.choice(["float64", "float32", "int64"])
    d = rng.randint(1, 4)
    n = rng.randint(d + 3, d + 7)
    use_w = (model == "bayes") and rng.choice([False, True])
    mode = rng.choice(["shifted", "shifted", "partial_shift", "ard_pruned", "centered"])

    if dtype == "int64":
        use_w = False
        half = n // 2
        top = [[rng.randint(1, 5) for _ in range(d)] for _ in range(half)]
        bot = [[-row[j] for j in range(d)] for row in top]
        Xc = top + bot + ([[0] * d] if n % 2 == 1 else [])
        if mode == "centered":
            shift = [0] * d
        elif mode == "partial_shift" and d >= 2:
            shift = [rng.choice([-40, 20, 40]) if j == 0 else 0 for j in range(d)]
        else:
            shift = [rng.choice([-40, -20, 20, 40]) for _ in range(d)]
        X = [[Xc[i][j] + shift[j] for j in range(d)] for i in range(n)]
        weights = None
    else:
        raw = [[round(rng.uniform(-3.0, 3.0), 3) for _ in range(d)] for _ in range(n)]
        weights = [round(rng.uniform(0.5, 3.0), 2) for _ in range(n)] if use_w else None
        if weights is not None:
            wsum = sum(weights)
            means = [sum(raw[i][j] * weights[i] for i in range(n)) / wsum for j in range(d)]
        else:
            means = [sum(raw[i][j] for i in range(n)) / n for j in range(d)]
        Xc = [[raw[i][j] - means[j] for j in range(d)] for i in range(n)]
        if mode == "centered":
            X = Xc
        elif mode == "partial_shift" and d >= 2:
            shift = [rng.choice([-1.0, 1.0]) * round(rng.uniform(12.0, 45.0), 2) if j == 0 else 0.0 for j in range(d)]
            X = [[Xc[i][j] + shift[j] for j in range(d)] for i in range(n)]
        else:
            shift = [rng.choice([-1.0, 1.0]) * round(rng.uniform(12.0, 45.0), 2) for _ in range(d)]
            X = [[Xc[i][j] + shift[j] for j in range(d)] for i in range(n)]

    if mode == "ard_pruned" and model == "ard":
        intercept = rng.uniform(-5.0, 5.0) if fi else 0.0
        y = [round(intercept + rng.uniform(-0.15, 0.15), 3) for _ in range(n)]
    else:
        slopes = [rng.choice([-1.0, 1.0]) * rng.uniform(1.5, 3.5) for _ in range(d)]
        intercept = rng.uniform(-5.0, 5.0) if fi else 0.0
        y = [
            round(intercept + sum(X[i][j] * slopes[j] for j in range(d)) + rng.uniform(-0.2, 0.2), 3)
            for i in range(n)
        ]
    delta = [rng.choice([-1.0, 1.0]) * round(rng.uniform(3.0, 15.0), 2) for _ in range(d)]

    return {
        "model": model,
        "X": X,
        "y": y,
        "fit_intercept": fi,
        "weights": weights,
        "dtype": dtype,
        "delta": delta,
    }


def applies(p):
    if not p["fit_intercept"]:
        return False
    X = p["X"]
    n, d = len(X), len(X[0])
    weights = p["weights"] if p["model"] == "bayes" else None
    if weights is not None:
        wsum = sum(weights)
        means = [sum(X[i][j] * weights[i] for i in range(n)) / wsum for j in range(d)]
    else:
        means = [sum(X[i][j] for i in range(n)) / n for j in range(d)]
    return any(abs(m) > 1e-7 for m in means)


def workaround(p):
    import numpy as np
    from sklearn.linear_model import ARDRegression, BayesianRidge

    dt_name = p["dtype"]
    dt = np.float32 if dt_name == "float32" else (np.int64 if dt_name == "int64" else np.float64)
    out_dt = np.float32 if dt_name == "float32" else np.float64

    Xa = np.asarray(p["X"], dtype=dt)
    ya = np.asarray(p["y"], dtype=out_dt)
    if p["model"] == "bayes":
        sw = None if p["weights"] is None else np.asarray(p["weights"], dtype=out_dt)
        reg = BayesianRidge(fit_intercept=p["fit_intercept"]).fit(Xa, ya, sample_weight=sw)
    else:
        reg = ARDRegression(fit_intercept=p["fit_intercept"]).fit(Xa, ya)

    X_raw = p["X"]
    n, d = len(X_raw), len(X_raw[0])
    if not p["fit_intercept"]:
        c = [0.0] * d
    elif p["model"] == "bayes" and p["weights"] is not None:
        wsum = sum(p["weights"])
        c = [sum(X_raw[i][j] * p["weights"][i] for i in range(n)) / wsum for j in range(d)]
    else:
        c = [sum(X_raw[i][j] for i in range(n)) / n for j in range(d)]

    delta = p["delta"]
    x_test = np.asarray(
        [[c[j] + delta[j] for j in range(d)], [c[j] - delta[j] for j in range(d)]],
        dtype=out_dt,
    )
    Xc = x_test - np.asarray(reg.X_offset_, dtype=out_dt)
    if p["model"] == "ard":
        Xc = Xc[:, reg.lambda_ < reg.threshold_lambda]
    sig_sq = ((Xc @ reg.sigma_) * Xc).sum(axis=1)
    std = np.sqrt(sig_sq + 1.0 / reg.alpha_)
    return float(std[0]) - float(std[1])
