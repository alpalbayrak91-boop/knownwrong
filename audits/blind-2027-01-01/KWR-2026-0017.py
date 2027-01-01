import math


def _is_numeric_key(k):
    if isinstance(k, bool) or k is None:
        return False
    if not isinstance(k, (int, float)):
        return False
    return not math.isnan(float(k))


def applies(p):
    if p.get('as_index', False):
        return False
    op = p['op']
    if op not in ('std', 'sem'):
        return False
    keys = p['keys']
    if not keys:
        return False
    valid_keys = [k for k in keys if k is not None and not (isinstance(k, float) and math.isnan(k))]
    if not valid_keys or not all(_is_numeric_key(k) for k in valid_keys):
        return False
    if op == 'std':
        return any(k not in (0, 1) for k in valid_keys)
    return any(k != 1 for k in valid_keys)


def workaround(p):
    import pandas as pd

    df = pd.DataFrame({'a': p['keys'], 'b': p['vals']})
    gb = df.groupby('a', as_index=True)
    obj = gb['b'] if p.get('select', False) else gb
    op = p['op']
    result = (
        obj.agg(op)
        if p.get('method', 'direct') == 'agg'
        else getattr(obj, op)(ddof=p.get('ddof', 1))
    )
    result = result.reset_index()
    return [
        [
            None if pd.isna(row[0]) else round(float(row[0]), 6),
            None if pd.isna(row[1]) else round(float(row[1]), 6),
        ]
        for row in result[['a', 'b']].values.tolist()
    ]
