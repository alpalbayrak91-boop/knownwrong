import math


def applies(p):
    exposure = p['exposure']
    offset = p['offset']
    if exposure is None and offset is None:
        return False
    n = len(p['y'])
    eff = [float(v) for v in offset] if offset is not None else [0.0] * n
    if p['family'] != 'Gaussian' and exposure is not None:
        eff = [e + math.log(float(ex)) for e, ex in zip(eff, exposure)]
    return any(abs(v - eff[0]) > 1e-12 for v in eff)


def workaround(p):
    import numpy as np
    import statsmodels.api as sm
    y = np.asarray(p['y'], dtype=float)
    n = len(y)
    ones = np.ones((n, 1))
    fam = sm.families.Poisson() if p['family'] == 'Poisson' else sm.families.Gamma(sm.families.links.log()) if p['family'] == 'Gamma' else sm.families.Gaussian()
    kw = {k: np.asarray(p[k], dtype=float) for k in ('exposure', 'offset', 'freq_weights', 'var_weights') if p[k] is not None}
    null_res = sm.GLM(y, ones, family=fam, **kw).fit()
    attr = p['attr']
    if attr == 'null':
        return [float(v) for v in np.asarray(null_res.fittedvalues, dtype=float).tolist()]
    if attr == 'llnull':
        return float(null_res.llf)
    return float(null_res.deviance)
