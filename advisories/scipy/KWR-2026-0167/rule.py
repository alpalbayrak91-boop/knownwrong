import random


def sample(rng: random.Random):
    dtype = rng.choice(["float64", "float64", "complex128", "float32"])
    order = rng.choice([0, 1, 2, 3, 4, 5])
    mode = rng.choice(["constant", "nearest", "reflect", "mirror", "wrap"])
    ndim = rng.choice([1, 2])
    use_output = rng.choice([False, True])
    vals_pool = [0.1, 0.2, 0.3, 0.7, 0.9, 1.1, 1.0 / 3.0, 2.0 / 3.0, 1.0, 2.0, 3.0, 4.0]
    if ndim == 1:
        n = rng.choice([1, 2, 3, 4, 5])
        if dtype == "complex128":
            data = [[rng.choice(vals_pool), rng.choice(vals_pool)] for _ in range(n)]
        else:
            data = [rng.choice(vals_pool) for _ in range(n)]
        z = rng.choice([1, 1.0, [1]])
    else:
        r = rng.choice([2, 3])
        c = rng.choice([2, 3])
        if dtype == "complex128":
            data = [[[rng.choice(vals_pool), rng.choice(vals_pool)] for _ in range(c)] for _ in range(r)]
        else:
            data = [[rng.choice(vals_pool) for _ in range(c)] for _ in range(r)]
        z = rng.choice([1, 1.0, [1, 1]])
    return {
        "data": data,
        "dtype": dtype,
        "order": order,
        "zoom": z,
        "mode": mode,
        "prefilter": True,
        "use_output": use_output,
    }


def applies(p):
    if p["dtype"] not in ("float64", "float32", "complex128"):
        return False
    if p["order"] < 2 or not p.get("prefilter", True) or not p["data"]:
        return False
    z = p["zoom"]
    return (z == 1) if not isinstance(z, (list, tuple)) else all(v == 1 for v in z)


def workaround(p):
    import numpy as np

    if p["dtype"] == "complex128":
        raw = np.asarray(p["data"], dtype=np.float64)
        arr = raw[..., 0] + 1j * raw[..., 1]
    else:
        arr = np.asarray(p["data"], dtype=getattr(np, p["dtype"]))
    out = arr.copy()
    if p["dtype"] == "complex128":
        return np.stack([out.real, out.imag], axis=-1).tolist()
    return out.tolist()
