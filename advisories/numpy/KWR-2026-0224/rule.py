import random


def _make_nested(rng, shape):
    if not shape:
        return rng.randint(0, 20)
    return [_make_nested(rng, shape[1:]) for _ in range(shape[0])]


def _shape(x):
    s = []
    cur = x
    while isinstance(cur, list):
        s.append(len(cur))
        cur = cur[0] if cur else None
    return tuple(s)


def sample(rng: random.Random):
    ndim = rng.choice([2, 2, 3])
    if ndim == 2:
        shape = (rng.randint(2, 5), rng.randint(2, 5))
    else:
        shape = (rng.randint(2, 4), rng.randint(2, 4), rng.randint(2, 4))
    axis = rng.choice(list(range(-ndim, ndim)))
    kind = rng.choice(["list", "list", "tuple", "ndarray"])
    ax = axis % ndim
    length = shape[ax]
    if rng.random() < 0.75:
        spec = rng.randint(1, max(2, max(shape[0], length)))
    else:
        k = rng.randint(1, max(1, length - 1))
        spec = sorted(rng.sample(range(1, length), k)) if length > 1 else [1]
    return {"ary": _make_nested(rng, shape), "spec": spec, "axis": axis, "kind": kind}


def _div_points(total, spec):
    if isinstance(spec, int):
        q, r = divmod(total, spec)
        pts = [0]
        for i in range(spec):
            pts.append(pts[-1] + q + (1 if i < r else 0))
        return pts
    return [0] + list(spec) + [total]


def applies(p):
    if p["kind"] == "ndarray":
        return False
    shape = _shape(p["ary"])
    ax = p["axis"] % len(shape)
    if ax == 0:
        return False
    rows, target = shape[0], shape[ax]
    if rows == target:
        return False
    if isinstance(p["spec"], int):
        got = _div_points(rows, p["spec"])
        want = _div_points(target, p["spec"])
        return any(
            (min(got[i], target), min(got[i + 1], target)) != (min(want[i], target), min(want[i + 1], target))
            for i in range(len(want) - 1)
        )
    return rows < target and (not p["spec"] or p["spec"][-1] < target)


def workaround(p):
    import numpy as np

    parts = np.array_split(np.asarray(p["ary"]), p["spec"], axis=p["axis"])
    return [part.tolist() for part in parts]
