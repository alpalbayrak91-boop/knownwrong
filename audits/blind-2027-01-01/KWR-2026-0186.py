def _center(X, fi, weights):
    d = len(X[0])
    if not fi:
        return [0.0] * d
    n = len(X)
    if weights is not None:
        wsum = sum(weights)
        return [sum(X[i][j] * weights[i] for i in range(n)) / wsum for j in range(d)]
    return [sum(X[i][j] for i in range(n)) / n for j in range(d)]


def applies(p):
    if not p['fit_intercept']:
        return False
    weights = p.get('weights') if p['model'] == 'bayes' else None
    means = _center(p['X'], True, weights)
    return any(abs(m) > 1e-7 for m in means)


def workaround(p):
    import numpy as np
    from sklearn.linear_model import ARDRegression, BayesianRidge

    dt_name = p.get('dtype', 'float64')
    dt = np.float32 if dt_name == 'float32' else np.int64 if dt_name == 'int64' else np.float64
    out_dt = np.float32 if dt_name == 'float32' else np.float64
    Xa = np.asarray(p['X'], dtype=dt)
    ya = np.asarray(p['y'], dtype=out_dt)
    if p['model'] == 'bayes':
        sw = None if p.get('weights') is None else np.asarray(p['weights'], dtype=out_dt)
        reg = BayesianRidge(fit_intercept=p['fit_intercept']).fit(Xa, ya, sample_weight=sw)
    else:
        reg = ARDRegression(fit_intercept=p['fit_intercept']).fit(Xa, ya)
    c = _center(p['X'], p['fit_intercept'], p.get('weights') if p['model'] == 'bayes' else None)
    delta = p['delta']
    x_test = np.asarray(
        [[c[j] + delta[j] for j in range(len(c))], [c[j] - delta[j] for j in range(len(c))]],
        dtype=out_dt,
    )
    Xc = x_test - reg.X_offset_
    if p['model'] != 'bayes':
        mask = reg.lambda_ < reg.threshold_lambda
        Xc = Xc[:, mask]
    std = np.sqrt(((Xc @ reg.sigma_) * Xc).sum(axis=1) + 1.0 / reg.alpha_)
    return float(std[0]) - float(std[1])
