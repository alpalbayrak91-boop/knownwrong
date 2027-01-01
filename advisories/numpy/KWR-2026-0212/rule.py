import math
import random


def _make_nested(rng, shape, choices):
    if not shape:
        return float(rng.choice(choices))
    return [_make_nested(rng, shape[1:], choices) for _ in range(shape[0])]


def _shape(x):
    s = []
    cur = x
    while isinstance(cur, list):
        s.append(len(cur))
        cur = cur[0] if cur else None
    return tuple(s)


def _flatten(x):
    if isinstance(x, list):
        out = []
        for item in x:
            out.extend(_flatten(item))
        return out
    return [x]


def sample(rng: random.Random):
    fn = rng.choice(["quantile", "percentile", "nanquantile", "nanpercentile"])
    is_3d = (fn in ("nanquantile", "nanpercentile") and rng.random() < 0.65) or rng.random() < 0.30
    if is_3d:
        if fn in ("nanquantile", "nanpercentile"):
            d = rng.choice([2, 3])
            shape = (d, d, d)
            axis = rng.choice([(0, 1), (0, 2), (1, 2), (-3, -1), [0, 2], (0, 1, 2), None])
        else:
            shape = (rng.choice([2, 3]), rng.choice([2, 3]), rng.choice([2, 3]))
            axis = rng.choice([(0, 1), (1, 2), (0, 2), (-2, -1), [1, 2], (0, 1, 2), None])
    else:
        shape = (rng.choice([2, 3]), rng.choice([2, 3]))
        axis = rng.choice([(0, 1), (1, 0), (-2, -1), (0, -1), [0, 1], [1, 0], None, 0, 1])

    a = _make_nested(rng, shape, list(range(-5, 12)))
    if rng.random() < 0.25:
        c = rng.choice([1.0, 2.0, 5.0])
        w = _make_nested(rng, shape, [c])
    else:
        w = _make_nested(rng, shape, [1.0, 2.0, 5.0, 20.0, 200.0])
    q0 = rng.choice([0.1, 0.25, 0.4, 0.5, 0.6, 0.75, 0.9])
    q = q0 * 100.0 if fn in ("percentile", "nanpercentile") else q0
    return {"fn": fn, "a": a, "w": w, "q": q, "axis": axis}


def applies(p):
    axis = p["axis"]
    if not isinstance(axis, (tuple, list)):
        return False
    sh = _shape(p["a"])
    ndim = len(sh)
    red_set = {ax % ndim for ax in axis}
    if len(red_set) < 2:
        return False
    flat_a = _flatten(p["a"])
    if p["fn"] in ("nanquantile", "nanpercentile"):
        if len(red_set) >= ndim:
            return False
        kept = sorted(ax for ax in range(ndim) if ax not in red_set)
        if kept == list(range(len(kept))):
            return False
        if any(v is None or math.isnan(float(v)) for v in flat_a):
            return False
        if any(sh[kept[i]] > sh[i] for i in range(len(kept))):
            return False
    flat_w = _flatten(p["w"])
    return len(set(flat_w)) > 1 and len(set(flat_a)) > 1


def workaround(p):
    import numpy as np

    a = np.asarray(p["a"], dtype=float)
    w = np.asarray(p["w"], dtype=float)
    fn = getattr(np, p["fn"])
    axis = p["axis"]
    if isinstance(axis, (tuple, list)) and len(axis) >= 2:
        red = tuple(ax % a.ndim for ax in axis)
        kept = tuple(ax for ax in range(a.ndim) if ax not in red)
        nkeep = len(kept)
        if nkeep == 0:
            res = fn(a.ravel(), p["q"], axis=None, weights=w.ravel(), method="inverted_cdf")
        else:
            dest = tuple(range(nkeep))
            a_m = np.moveaxis(a, kept, dest)
            w_m = np.moveaxis(w, kept, dest)
            new_shape = a_m.shape[:nkeep] + (-1,)
            res = fn(a_m.reshape(new_shape), p["q"], axis=-1, weights=w_m.reshape(new_shape), method="inverted_cdf")
    else:
        res = fn(a, p["q"], axis=axis, weights=w, method="inverted_cdf")
    if axis in (0, 1) and a.ndim == 2:
        return float(np.asarray(res).ravel()[0])
    out = np.asarray(res, dtype=float).tolist()
    return float(out) if isinstance(out, (int, float)) else out
