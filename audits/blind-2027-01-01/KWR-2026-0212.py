import math


def _shape(x):
    s, cur = [], x
    while isinstance(cur, (list, tuple)):
        s.append(len(cur))
        cur = cur[0] if cur else None
    return tuple(s)


def _flatten(x):
    if isinstance(x, (list, tuple)):
        out = []
        for item in x:
            out.extend(_flatten(item))
        return out
    return [x]


def applies(p):
    fn = p.get('fn')
    if fn not in ('quantile', 'percentile', 'nanquantile', 'nanpercentile'):
        return False
    axis = p.get('axis')
    if not isinstance(axis, (tuple, list)):
        return False
    sh = _shape(p['a'])
    ndim = len(sh)
    red_set = {ax % ndim for ax in axis}
    if len(red_set) < 2:
        return False
    raw_a = _flatten(p['a'])
    if fn in ('nanquantile', 'nanpercentile'):
        if len(red_set) >= ndim:
            return False
        kept = sorted(i for i in range(ndim) if i not in red_set)
        if kept == list(range(len(kept))):
            return False
        if any(v is None or math.isnan(float(v)) for v in raw_a):
            return False
        if any(sh[kept[i]] > sh[i] for i in range(len(kept))):
            return False
    a_vals = [float(v) for v in raw_a if v is not None and not math.isnan(float(v))]
    w_vals = [float(v) for v in _flatten(p['w']) if v is not None and not math.isnan(float(v))]
    return len(set(a_vals)) > 1 and len(set(w_vals)) > 1


def workaround(p):
    import numpy as np

    fn = getattr(np, p['fn'])
    a = np.asarray(p['a'], dtype=float)
    w = np.asarray(p['w'], dtype=float)
    axis = p['axis']
    if axis is None:
        res = fn(a.ravel(), p['q'], axis=None, weights=w.ravel(), method='inverted_cdf')
    elif isinstance(axis, (tuple, list)):
        red_axes = tuple(ax % a.ndim for ax in axis)
        kept_axes = tuple(i for i in range(a.ndim) if i not in red_axes)
        if not kept_axes:
            res = fn(a.ravel(), p['q'], axis=None, weights=w.ravel(), method='inverted_cdf')
        else:
            a_moved = np.moveaxis(a, kept_axes, list(range(len(kept_axes))))
            w_moved = np.moveaxis(w, kept_axes, list(range(len(kept_axes))))
            kept_shape = tuple(a.shape[i] for i in kept_axes)
            a_flat = a_moved.reshape(*kept_shape, -1)
            w_flat = w_moved.reshape(*kept_shape, -1)
            res = fn(a_flat, p['q'], axis=-1, weights=w_flat, method='inverted_cdf')
    else:
        res = fn(a, p['q'], axis=axis, weights=w, method='inverted_cdf')
    if axis in (0, 1) and a.ndim == 2:
        return float(np.asarray(res).ravel()[0])
    out = np.asarray(res, dtype=float).tolist()
    return float(out) if isinstance(out, (int, float)) else out
