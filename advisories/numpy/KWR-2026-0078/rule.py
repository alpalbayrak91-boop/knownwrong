import random


def _rand_nested(rng, shape, dt_name):
    if not shape:
        if dt_name.startswith("complex"):
            return complex(float(rng.randint(-4, 5)), float(rng.randint(-3, 3)))
        if dt_name == "int64":
            return rng.randint(-4, 5)
        return float(rng.randint(-4, 5))
    return [_rand_nested(rng, shape[1:], dt_name) for _ in range(shape[0])]


def _shape(x):
    s = []
    cur = x
    while isinstance(cur, list):
        s.append(len(cur))
        cur = cur[0] if cur else None
    return tuple(s)


def _bcast_batch(sa, sb):
    ba, bb = sa[:-2], sb[:-2]
    nd = max(len(ba), len(bb))
    pa = (1,) * (nd - len(ba)) + ba
    pb = (1,) * (nd - len(bb)) + bb
    return tuple(max(x, y) for x, y in zip(pa, pb))


def sample(rng: random.Random):
    dt_name = rng.choice(["float64", "float32", "complex64", "complex128", "int64"])
    mode = rng.choice(["2d", "3d_same", "3d_bcast_2d_3d", "3d_bcast_1_B", "4d_mixed"])
    m = rng.choice([1, 2, 3, 4])
    k = rng.choice([1, 2, 3, 4])
    n = rng.choice([1, 2, 3, 4])
    if mode == "2d":
        ba, bb = (), ()
    elif mode == "3d_same":
        b = rng.choice([1, 2, 3])
        ba, bb = (b,), (b,)
    elif mode == "3d_bcast_2d_3d":
        b = rng.choice([2, 3])
        ba, bb = ((), (b,)) if rng.random() < 0.5 else ((b,), ())
    elif mode == "3d_bcast_1_B":
        b = rng.choice([2, 3])
        ba, bb = ((1,), (b,)) if rng.random() < 0.5 else ((b,), (1,))
    else:
        ba = (rng.choice([1, 2]), rng.choice([1, 2]))
        bb = ba
    out_kind = rng.choice([None, None, "F", "F_strided", "C_strided"])
    order = None if out_kind is not None else rng.choice(["F", "F", "C", "K", "A"])
    f_inputs = rng.choice([False, True])
    return {
        "a": _rand_nested(rng, ba + (m, k), dt_name),
        "b": _rand_nested(rng, bb + (k, n), dt_name),
        "dtype": dt_name,
        "order": order,
        "out_kind": out_kind,
        "f_inputs": f_inputs,
    }


def applies(p):
    if p["dtype"] not in ("float32", "float64", "complex64", "complex128"):
        return False
    sa = _shape(p["a"])
    sb = _shape(p["b"])
    m, k, n = sa[-2], sa[-1], sb[-1]
    if m < 2 or k < 2 or n < 2:
        return False
    if p["out_kind"] == "F_strided":
        return True
    bshape = _bcast_batch(sa, sb)
    batch = 1
    for d in bshape:
        batch *= d
    if not bshape or batch < 2:
        return False
    if p["out_kind"] == "F":
        return True
    if p["out_kind"] is not None:
        return False
    return p["order"] == "F" or (p["order"] == "A" and p["f_inputs"])


def workaround(p):
    import numpy as np

    dt = getattr(np, p["dtype"])
    a = np.array(p["a"], dtype=dt)
    b = np.array(p["b"], dtype=dt)
    if p["f_inputs"]:
        a = np.asfortranarray(a)
        b = np.asfortranarray(b)
    res = np.matmul(a, b)
    if p["order"] == "F" or (p["order"] == "A" and p["f_inputs"]) or p["out_kind"] in ("F", "F_strided"):
        res = np.asfortranarray(res)
    return res.tolist()
