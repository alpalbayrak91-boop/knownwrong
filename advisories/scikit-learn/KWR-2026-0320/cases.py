"""BayesianRidge.sigma_ and predict(return_std=True) omit null-space covariance when p > n."""


def cases():
    return [
        ("p=3, n=2, fit_intercept=False, sigma_ trace", True, {
            "X": [[1.0, 0.0, 1.0], [0.0, 1.0, 1.0]], "y": [1.0, 2.0],
            "fit_intercept": False, "weights": None, "container": "float64", "fn": "fit",
        }),
        ("p=4, n=2, fit_intercept=True, weighted sigma_ trace", True, {
            "X": [[1.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 1.0]], "y": [1.0, -1.0],
            "fit_intercept": True, "weights": [1.0, 2.0], "container": "float32", "fn": "fit",
        }),
        ("p=4, n=3, fit_intercept=False, predict(return_std=True) in null space", True, {
            "X": [[1.0, 1.0, 1.0, 1.0], [1.0, -1.0, 1.0, -1.0], [1.0, 1.0, -1.0, -1.0]],
            "y": [1.0, 2.0, 3.0],
            "fit_intercept": False, "weights": None, "container": "float64", "fn": "predict",
            "x_null": [1.0, -1.0, -1.0, 1.0],
        }),
        ("near miss: square design, p=n=3, fit_intercept=True", False, {
            "X": [[1.0, 0.0, 1.0], [0.0, 1.0, 1.0], [1.0, 1.0, -1.0]], "y": [1.0, 2.0, 1.0],
            "fit_intercept": True, "weights": None, "container": "float64", "fn": "fit",
        }),
        ("near miss: square rank-deficient design, p=n=3", False, {
            "X": [[1.0, 2.0, 3.0], [2.0, 4.0, 6.0], [3.0, 6.0, 9.0]], "y": [1.0, 2.0, 3.0],
            "fit_intercept": False, "weights": None, "container": "float64", "fn": "fit",
        }),
        ("near miss: tall design, p=2 and n=4", False, {
            "X": [[1.0, 0.0], [0.0, 1.0], [1.0, 1.0], [1.0, -1.0]], "y": [1.0, 2.0, 3.0, 0.0],
            "fit_intercept": True, "weights": [1.0, 1.5, 0.5, 2.0], "container": "list", "fn": "fit",
        }),
    ]


def _make_inputs(p):
    import numpy as np

    kind = p.get("container", "float64")
    if kind == "list":
        dt = np.float64
        X_in = p["X"]
        y_in = p["y"]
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
    sw = None if p.get("weights") is None else np.asarray(p["weights"], dtype=dt)
    return X_in, y_in, sw, dt


def _evaluate_covariance(reg, p, dt):
    import numpy as np

    Xa = np.asarray(p["X"], dtype=dt).astype(np.float64)
    d = Xa.shape[1]
    lam = float(reg.lambda_)
    alpha = float(reg.alpha_)
    if p.get("fn", "fit") == "predict":
        xv = np.asarray([p["x_null"]], dtype=dt)
        _, std = reg.predict(xv, return_std=True)
        x_raw = np.asarray(p["x_null"], dtype=np.float64)
        norm_sq = float(np.sum(x_raw ** 2))
        quad = float(float(std[0]) ** 2 - 1.0 / alpha)
        return float(quad * lam / norm_sq) * float(d)

    Xc = Xa - np.asarray(reg.X_offset_, dtype=np.float64) if p["fit_intercept"] else Xa
    if p.get("weights") is not None:
        w = np.asarray(p["weights"], dtype=dt).astype(np.float64)
        Xw = Xc * np.sqrt(w)[:, None]
        xtwx = Xw.T @ Xw
    else:
        Xw = Xc
        xtwx = Xc.T @ Xc
    prec = lam * np.eye(d) + alpha * xtwx
    S = np.asarray(reg.sigma_, dtype=np.float64)

    if dt == np.float64:
        return float(np.trace(S @ prec))

    Q, R = np.linalg.qr(Xw.T, mode="complete")
    row_norms = np.linalg.norm(R, axis=1)
    rmax = float(np.max(row_norms)) if row_norms.size else 0.0
    mask_row = row_norms > 1e-5 * max(1.0, rmax)
    r = int(np.sum(mask_row))
    Q_row = Q[:, mask_row]
    Q_null = Q[:, ~mask_row]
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


def observed(p):
    from sklearn.linear_model import BayesianRidge

    X_in, y_in, sw, dt = _make_inputs(p)
    X_fit = X_in.copy() if hasattr(X_in, "copy") else [row[:] for row in X_in]
    reg = BayesianRidge(fit_intercept=p["fit_intercept"], copy_X=p.get("copy_X", True)).fit(X_fit, y_in, sample_weight=sw)
    return _evaluate_covariance(reg, p, dt)


def expected(p):
    return float(len(p["X"][0]))


def same(a, b):
    return abs(a - b) <= 2e-3 * max(1.0, abs(b))
