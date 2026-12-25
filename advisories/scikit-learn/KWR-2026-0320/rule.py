import random


def _null_vector(X, fi, weights):
    n = len(X)
    d = len(X[0])
    if fi:
        if weights is not None:
            wsum = sum(weights)
            means = [sum(X[i][j] * weights[i] for i in range(n)) / wsum for j in range(d)]
        else:
            means = [sum(X[i][j] for i in range(n)) / n for j in range(d)]
        a = [[X[i][j] - means[j] for j in range(d)] for i in range(n)]
    else:
        a = [row[:] for row in X]
    pivots = []
    r = 0
    for col in range(d):
        if r >= n:
            break
        piv = max(range(r, n), key=lambda i: abs(a[i][col]))
        if abs(a[piv][col]) <= 1e-9:
            continue
        a[r], a[piv] = a[piv], a[r]
        pv = a[r][col]
        a[r] = [v / pv for v in a[r]]
        for i in range(n):
            if i != r and abs(a[i][col]) > 0.0:
                fac = a[i][col]
                a[i] = [a[i][j] - fac * a[r][j] for j in range(d)]
        pivots.append(col)
        r += 1
    free = next(j for j in range(d) if j not in pivots)
    v = [0.0] * d
    v[free] = 1.0
    for row_idx, pcol in enumerate(pivots):
        v[pcol] = -a[row_idx][free]
    return v


def sample(rng: random.Random):
    fi = rng.choice([True, False])
    copy_X = rng.choice([True, False])
    container = rng.choice(["float64", "float32", "int64", "list"])
    use_w = rng.choice([False, True])
    if rng.random() < 0.55:
        n = rng.randint(1, 5) if not fi else rng.randint(2, 5)
        d = rng.randint(n + 1, n + 4)
        fn = rng.choice(["fit", "predict"]) if not fi else "fit"
    else:
        d = rng.randint(1, 5)
        n = rng.randint(max(2 if fi else 1, d), d + 3)
        fn = "fit"

    if container == "int64":
        X = [[rng.randint(-4, 4) for _ in range(d)] for _ in range(n)]
        if all(all(v == 0 for v in row) for row in X):
            X[0][0] = 1
    else:
        X = [[round(rng.uniform(-2.5, 2.5), 3) for _ in range(d)] for _ in range(n)]
        if rng.random() < 0.2 and n >= 2:
            X[-1] = [2.0 * v for v in X[0]]
    y = [round(rng.uniform(-3.0, 3.0), 3) for _ in range(n)]
    weights = [round(rng.uniform(0.5, 2.5), 2) for _ in range(n)] if use_w else None
    x_null = _null_vector(X, fi, weights) if fn == "predict" and d > n else None

    return {
        "X": X,
        "y": y,
        "fit_intercept": fi,
        "copy_X": copy_X,
        "weights": weights,
        "container": container,
        "fn": fn,
        "x_null": x_null,
    }


def applies(p):
    return len(p["X"][0]) > len(p["X"])


def workaround(p):
    import numpy as np
    from sklearn.linear_model import BayesianRidge

    kind = p["container"]
    if kind == "list":
        dt = np.float64
        X_in, y_in = [row[:] for row in p["X"]], p["y"]
    elif kind == "float32":
        dt = np.float32
        X_in = np.asarray(p["X"], dtype=np.float32)
        y_in = np.asarray(p["y"], dtype=np.float32)
    elif kind == "int64":
        dt = np.float64
        X_in = np.asarray(p["X"], dtype=np.int64)
        y_in = np.asarray(p["y"], dtype=np.float64)
    else:
        dt = np.float64
        X_in = np.asarray(p["X"], dtype=np.float64)
        y_in = np.asarray(p["y"], dtype=np.float64)
    sw = None if p["weights"] is None else np.asarray(p["weights"], dtype=dt)

    Xa = np.asarray(p["X"], dtype=dt).astype(np.float64)
    X_fit = X_in.copy() if hasattr(X_in, "copy") else [row[:] for row in X_in]
    reg = BayesianRidge(fit_intercept=p["fit_intercept"], copy_X=p.get("copy_X", True)).fit(
        X_fit, y_in, sample_weight=sw
    )
    d = Xa.shape[1]
    lam = float(reg.lambda_)
    alpha = float(reg.alpha_)
    Xc = Xa - np.asarray(reg.X_offset_, dtype=np.float64) if p["fit_intercept"] else Xa
    if sw is not None:
        w64 = sw.astype(np.float64)
        Xw = Xc * np.sqrt(w64)[:, None]
        xtwx = Xw.T @ Xw
    else:
        Xw = Xc
        xtwx = Xc.T @ Xc
    prec = lam * np.eye(d) + alpha * xtwx
    reg.sigma_ = np.linalg.inv(prec).astype(dt)

    if p["fn"] == "predict":
        xv = np.asarray([p["x_null"]], dtype=dt)
        _, std = reg.predict(xv, return_std=True)
        norm_sq = float(np.sum(np.asarray(p["x_null"], dtype=np.float64) ** 2))
        quad = float(float(std[0]) ** 2 - 1.0 / alpha)
        return float(quad * lam / norm_sq) * float(d)

    S = np.asarray(reg.sigma_, dtype=np.float64)
    if dt == np.float64:
        return float(np.trace(S @ prec))
    Q, R = np.linalg.qr(Xw.T, mode="complete")
    row_norms = np.linalg.norm(R, axis=1)
    rmax = float(np.max(row_norms)) if row_norms.size else 0.0
    mask_row = row_norms > 1e-5 * max(1.0, rmax)
    r = int(np.sum(mask_row))
    Q_row, Q_null = Q[:, mask_row], Q[:, ~mask_row]
    tr_null = lam * float(np.trace(Q_null.T @ S @ Q_null)) if r < d else 0.0
    if r == 0:
        return tr_null
    P_row = Q_row.T @ prec @ Q_row
    S_row = Q_row.T @ S @ Q_row
    f32_err_bound = 15.0 * d * np.finfo(np.float32).eps * float(np.linalg.norm(S) * np.linalg.norm(P_row))
    raw_row_tr = float(np.trace(S_row @ P_row))
    if f32_err_bound <= 1e-3:
        tr_row = raw_row_tr
    else:
        ok = abs(raw_row_tr - r) <= max(5e-3 * r, f32_err_bound) and float(np.trace(S_row)) >= -1e-5 / max(lam, 1e-12)
        tr_row = float(r) if ok else raw_row_tr
    return tr_null + tr_row
