import math


def _is_missing(v):
    return v is None or (isinstance(v, float) and math.isnan(v))


def applies(p):
    min_p = p['min_periods']
    if p.get('diag'):
        nx = [v for v in p['x'] if not _is_missing(v)]
        return min_p >= 1 and len(nx) == min_p
    pairs = [(a, b) for a, b in zip(p['x'], p['y']) if not _is_missing(a) and not _is_missing(b)]
    if len(pairs) < max(2, min_p):
        return False
    xs = [a for a, _ in pairs]
    ys = [b for _, b in pairs]
    return len(set(xs)) < len(xs) or len(set(ys)) < len(ys)


def workaround(p):
    import pandas as pd
    from scipy.stats import kendalltau
    df = pd.DataFrame({'x': p['x'], 'y': p['y']}, dtype=p['dtype'])
    min_p = p['min_periods']
    if p.get('diag'):
        n = int(df['x'].notna().sum())
        return 1.0 if n >= max(1, min_p) else None
    sub = df[['x', 'y']].dropna()
    if len(sub) < max(2, min_p):
        return None
    res = kendalltau(sub['x'], sub['y']).correlation
    return None if pd.isna(res) else float(res)
