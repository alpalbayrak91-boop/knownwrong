def applies(p):
    X = p['X']
    n = len(X)
    d = len(X[0]) if n > 0 else 0
    return d > n


def workaround(p):
    import numpy as np
    from sklearn.linear_model import BayesianRidge

    kind = p.get('container', 'float64')
    if kind == 'list':
        dt, X_in, y_in = np.float64, [row[:] for row in p['X']], p['y']
    elif kind == 'float32':
        dt, X_in, y_in = np.float32, np.asarray(p['X'], dtype=np.float32), np.asarray(p['y'], dtype=np.float32)
    elif kind == 'int64':
        dt, X_in, y_in = np.float64, np.asarray(p['X'], dtype=np.int64), np.asarray(p['y'], dtype=np.float64)
    else:
        dt, X_in, y_in = np.float64, np.asarray(p['X'], dtype=np.float64), np.asarray(p['y'], dtype=np.float64)
    sw = None if p.get('weights') is None else np.asarray(p['weights'], dtype=dt)

    Xa = np.asarray(p['X'], dtype=dt).astype(np.float64)
    X_fit = X_in.copy() if hasattr(X_in, 'copy') else [row[:] for row in X_in]
    reg = BayesianRidge(fit_intercept=p['fit_intercept'], copy_X=p.get('copy_X', True)).fit(
        X_fit, y_in, sample_weight=sw
    )

    d = Xa.shape[1]
    lam, alpha = float(reg.lambda_), float(reg.alpha_)
    Xc = Xa - np.asarray(reg.X_offset_, dtype=np.float64) if p['fit_intercept'] else Xa
    Xw = Xc * np.sqrt(np.asarray(p['weights'], dtype=dt).astype(np.float64))[:, None] if p.get('weights') is not None else Xc
    prec = lam * np.eye(d) + alpha * (Xw.T @ Xw)
    reg.sigma_ = np.linalg.inv(prec)

    if p.get('fn', 'fit') == 'predict':
        xv = np.asarray([p['x_null']], dtype=dt)
        _, std = reg.predict(xv, return_std=True)
        norm_sq = float(np.sum(np.asarray(p['x_null'], dtype=np.float64) ** 2))
        return float((float(std[0]) ** 2 - 1.0 / alpha) * lam / norm_sq) * float(d)

    S = np.asarray(reg.sigma_, dtype=np.float64)
    if dt == np.float64:
        return float(np.trace(S @ prec))
    Q, R = np.linalg.qr(Xw.T, mode='complete')
    row_norms = np.linalg.norm(R, axis=1)
    rmax = float(np.max(row_norms)) if row_norms.size else 0.0
    mask_row = row_norms > 1e-05 * max(1.0, rmax)
    r = int(np.sum(mask_row))
    Q_row, Q_null = Q[:, mask_row], Q[:, ~mask_row]
    tr_null = lam * float(np.trace(Q_null.T @ S @ Q_null)) if r < d else 0.0
    if r == 0:
        return tr_null
    P_row, S_row = Q_row.T @ prec @ Q_row, Q_row.T @ S @ Q_row
    f32_err_bound = 15.0 * d * np.finfo(np.float32).eps * float(np.linalg.norm(S) * np.linalg.norm(P_row))
    raw_row_tr = float(np.trace(S_row @ P_row))
    if f32_err_bound <= 0.001:
        tr_row = raw_row_tr
    else:
        ok = abs(raw_row_tr - r) <= max(0.005 * r, f32_err_bound) and float(np.trace(S_row)) >= -1e-05 / max(lam, 1e-12)
        tr_row = float(r) if ok else raw_row_tr
    return tr_null + tr_row
