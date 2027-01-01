def _make_endog(p):
    import numpy as np
    init, level = np.asarray(p['init'], dtype=float), float(p['level'])
    cycle = init + level if p['seasonal'] == 'add' else init * level
    min_obs = 10 + 2 * (len(init) // 2)
    return np.tile(cycle, max(4, (min_obs + len(init) - 1) // len(init)))


def applies(p):
    if p['seasonal'] not in ('add', 'mul'):
        return False
    init = [float(v) for v in p['init']]
    if len(init) <= 1:
        return False
    if p['init_method'] not in ('known', 'heuristic'):
        return False
    is_palindrome = all(abs(init[i] - init[-1 - i]) <= 1e-9 for i in range(len(init) // 2))
    return not is_palindrome


def workaround(p):
    import numpy as np
    from statsmodels.tsa.exponential_smoothing.ets import ETSModel
    m, endog = len(p['init']), _make_endog(p)
    kw = dict(error='add', trend=None, seasonal=p['seasonal'], seasonal_periods=m, initialization_method=p['init_method'])
    if p['init_method'] == 'known':
        kw['initial_level'] = float(p['level'])
        kw['initial_seasonal'] = np.asarray(p['init'], dtype=float)[::-1]
        model = ETSModel(endog, **kw)
    elif p['init_method'] == 'heuristic':
        base_model = ETSModel(endog, **kw)
        kw['initialization_method'] = 'known'
        kw['initial_level'] = base_model.initial_level
        kw['initial_seasonal'] = base_model.initial_seasonal[::-1]
        model = ETSModel(endog, **kw)
    else:
        model = ETSModel(endog, **kw)
    res = model.fit(disp=False) if p.get('method', 'smooth') == 'fit' else model.smooth([0.0001, 0.0001])
    return [float(v) for v in res.fittedvalues[:m]]
