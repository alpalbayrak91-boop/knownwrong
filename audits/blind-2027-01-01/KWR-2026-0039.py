import math


def applies(p):
    vals = p['values']
    if not vals:
        return False
    kind = p.get('kind', 'rolling')
    minp = p.get('min_periods')
    if kind in ('expanding', 'groupby_expanding'):
        min_p = 1 if minp is None else minp
        win = vals
    else:
        window = p['window']
        min_p = window if minp is None else minp
        win = vals[-window:]
    non_null = [v for v in win if v is not None and not (isinstance(v, float) and math.isnan(v))]
    n = len(non_null)
    if n < min_p:
        return False
    ddof = p.get('ddof', 1)
    return (len(set(non_null)) >= 2 and n >= ddof) or (n == 1 and ddof == 0)


def workaround(p):
    import pandas as pd
    dtype = p.get('dtype', 'float64')
    kind = p.get('kind', 'rolling')
    container = p.get('container', 'series')
    minp = p.get('min_periods')
    vals = p['values']
    ddof = p.get('ddof', 1)
    if kind in ('groupby_rolling', 'groupby_expanding'):
        df = pd.DataFrame({'g': ['a'] * len(vals), 'x': pd.Series(vals, dtype=dtype)})
        gb = df.groupby('g')
        if kind == 'groupby_rolling':
            w = gb.rolling(p['window'], min_periods=minp)
        else:
            w = gb.expanding(min_periods=1 if minp is None else minp)
        r = w.std(ddof=ddof, numeric_only=True) / (w.count(numeric_only=True) ** 0.5)
        r = r['x']
    else:
        obj = pd.DataFrame({'x': pd.Series(vals, dtype=dtype)}) if container == 'df' else pd.Series(vals, dtype=dtype)
        if kind == 'expanding':
            w = obj.expanding(min_periods=1 if minp is None else minp)
        else:
            w = obj.rolling(p['window'], min_periods=minp)
        if container == 'df':
            r = (w.std(ddof=ddof, numeric_only=True) / (w.count(numeric_only=True) ** 0.5))['x']
        else:
            r = w.std(ddof=ddof) / (w.count() ** 0.5)
    val = r.iloc[-1]
    return None if val != val else float(val)
