def applies(p):
    if p['mode'] == 'ardl':
        return False
    start = max(p['lags'], p['xlags'])
    lagged = p['y'][start - 1:-1]
    return any(float(v) != 0.0 for v in lagged)


def workaround(p):
    import numpy as np
    from statsmodels.tsa.ardl import ARDL, UECM
    y = np.asarray(p['y'], dtype=float).reshape(-1, 1)
    x = np.asarray(p['x'], dtype=float).reshape(-1, 1)
    mode, trend = p['mode'], p.get('trend', 'c')
    if mode == 'ardl':
        fit = ARDL(y, p['lags'], x, p['xlags'], trend=trend).fit()
        return np.asarray(fit.resid, dtype=float).reshape(-1).tolist()
    if mode == 'from_ardl':
        fit = UECM.from_ardl(ARDL(y, p['lags'], x, p['xlags'], trend=trend)).fit()
    else:
        fit = UECM(y, p['lags'], x, p['xlags'], trend=trend).fit()
    fv = np.asarray(fit.fittedvalues, dtype=float).reshape(-1)
    y_1d = np.asarray(p['y'], dtype=float).reshape(-1)
    resid = np.diff(y_1d)[-len(fv):] - fv
    return resid.tolist()
