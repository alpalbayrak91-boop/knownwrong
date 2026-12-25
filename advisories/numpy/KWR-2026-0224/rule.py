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
        shape = (rng.randint(1, 6), rng.randint(1, 6))
    else:
        shape = (rng.randint(1, 4), rng.randint(2, 4), rng.randint(1, 5))
    kind = rng.choice(["list", "list", "tuple", "ndarray"])
    use_seq = rng.random() < 0.42
    if use_seq:
        fn = rng.choice(["array_split", "split", "dsplit"] if ndim == 3 else ["array_split", "split"])
    else:
        fn = "array_split"
    axis = 2 if fn == "dsplit" else rng.choice(list(range(-ndim, ndim)))
    ax = axis % ndim
    length = shape[ax]
    if not use_seq:
        spec = rng.randint(1, max(2, max(shape[0], length) + 1))
    else:
        sub = rng.random()
        if sub < 0.15:
            spec = []
        elif sub < 0.35 and length >= 1:
            spec = [rng.randint(-length, -1)]
        elif sub < 0.55:
            spec = [length, length + 1] if length >= 1 else [1]
        else:
            k = rng.randint(1, max(1, min(3, length)))
            pool = list(range(1, max(2, length + 1)))
            spec = sorted(rng.sample(pool, min(k, len(pool))))
    return {"fn": fn, "ary": _make_nested(rng, shape), "spec": spec, "axis": axis, "kind": kind}


def applies(p):
    if p["kind"] == "ndarray":
        return False
    shape = _shape(p["ary"])
    fn_name = p.get("fn", "array_split")
    axis = 2 if fn_name == "dsplit" else p["axis"]
    ax = axis % len(shape)
    if ax == 0:
        return False
    rows, target = shape[0], shape[ax]
    if rows == target:
        return False
    spec = p["spec"]
    if isinstance(spec, int):
        if rows < target:
            return spec >= 1
        return target >= 2 and 2 <= spec < rows
    return rows < target and (len(spec) == 0 or spec[-1] < target)


def workaround(p):
    import numpy as np

    arr = np.asarray(p["ary"])
    fn_name = p.get("fn", "array_split")
    if fn_name == "dsplit":
        parts = np.dsplit(arr, p["spec"])
    elif fn_name == "split":
        parts = np.split(arr, p["spec"], axis=p["axis"])
    else:
        parts = np.array_split(arr, p["spec"], axis=p["axis"])
    return [part.tolist() for part in parts]
