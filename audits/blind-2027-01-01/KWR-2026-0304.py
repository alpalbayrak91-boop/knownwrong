def _make_endog(p):
    import numpy as np
    import pandas as pd
    values, idx = p['values'], p['index']
    if idx == 'datetime':
        return pd.Series(values, index=pd.date_range('2018-01-01', periods=len(values), freq='D'))
    return pd.Series(values) if idx == 'range_series' else np.asarray(values, dtype=float) if idx == 'ndarray' else list(values)


def applies(p):
    if p['index'] == 'datetime':
        return False
    if p.get('explicit_start'):
        return False
    vals = p['values']
    if len(vals) < 2:
        return False
    return abs(float(vals[-1]) - float(vals[-2])) > 1e-9


def workaround(p):
    from statsmodels.tsa.holtwinters import ExponentialSmoothing, Holt
    endog, kind = _make_endog(p), p['model']
    fitted = Holt(endog, initialization_method='estimated').fit() if kind == 'holt' else ExponentialSmoothing(endog, trend='add' if kind == 'es_add' else 'mul', initialization_method='estimated').fit()
    pred = fitted.predict(start=len(p['values']))
    return float(pred.tolist()[0])
