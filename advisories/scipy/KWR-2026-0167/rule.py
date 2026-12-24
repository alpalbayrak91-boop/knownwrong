import random

SUPPORTED_DTYPES = (
    "float64", "float32", "complex128", "complex64",
    "uint8", "int16", "int32", "int64",
)


def _gen_nested(rng: random.Random, shape, val_fn):
    if len(shape) == 1:
        return [val_fn() for _ in range(shape[0])]
    return [_gen_nested(rng, shape[1:], val_fn) for _ in range(shape[0])]


def sample(rng: random.Random):
    dtype = rng.choice([
        "float64", "float64", "float32", "complex128", "complex64",
        "uint8", "int16", "int32",
    ])
    order = rng.choice([0, 1, 2, 3, 4, 5])
    prefilter = True if order >= 2 else rng.choice([True, False])
    mode = rng.choice([
        "constant", "nearest", "reflect", "mirror", "wrap",
        "grid-constant", "grid-mirror", "grid-wrap",
    ])
    ndim = rng.choice([1, 2, 3])
    shape = [rng.randint(1, 5 if ndim < 3 else 3) for _ in range(ndim)]
    zoom = rng.choice([
        1, 1.0, [1] * ndim, [1.0] * ndim,
        [rng.choice([1, 1.0]) for _ in range(ndim)],
    ])
    use_output = rng.choice([False, True])
    output_dtype = None
    if not use_output and dtype == "float64" and rng.random() < 0.2:
        output_dtype = rng.choice(["float32", "float64"])

    if dtype in ("uint8", "int16", "int32"):
        lo = 0 if dtype == "uint8" else (-2000 if dtype == "int16" else -50)
        hi = 255 if dtype == "uint8" else (2000 if dtype == "int16" else 50)
        data = _gen_nested(rng, shape, lambda: rng.randint(lo, hi))
    else:
        vals_pool = [0.0, 0.1, 0.2, 0.3, 0.7, 0.9, 1.1, 1.0 / 3.0, 2.0 / 3.0, -1.0 / 7.0, 1.0, 2.0, 4.0]
        full_shape = shape + ([2] if dtype in ("complex128", "complex64") else [])
        data = _gen_nested(rng, full_shape, lambda: rng.choice(vals_pool))

    p = {
        "data": data,
        "dtype": dtype,
        "order": order,
        "zoom": zoom,
        "mode": mode,
        "prefilter": prefilter,
        "use_output": use_output,
    }
    if output_dtype is not None:
        p["output_dtype"] = output_dtype
    return p


def applies(p):
    if p["dtype"] not in SUPPORTED_DTYPES:
        return False
    if p["order"] < 2 or not p.get("prefilter", True) or not p["data"]:
        return False
    z = p["zoom"]
    return (z == 1) if not isinstance(z, (list, tuple)) else all(v == 1 for v in z)


def workaround(p):
    import numpy as np

    if p["dtype"] in ("complex128", "complex64"):
        base_dt = np.float64 if p["dtype"] == "complex128" else np.float32
        raw = np.asarray(p["data"], dtype=base_dt)
        arr = (raw[..., 0] + 1j * raw[..., 1]).astype(getattr(np, p["dtype"]))
    else:
        arr = np.asarray(p["data"], dtype=getattr(np, p["dtype"]))

    target_dt = p.get("output_dtype") or p["dtype"]
    if p.get("output_dtype") is not None:
        out = arr.astype(getattr(np, target_dt), copy=True)
    elif p.get("use_output", False):
        out = np.empty_like(arr)
        out[...] = arr
    else:
        out = arr.copy()

    if target_dt in ("complex128", "complex64"):
        return np.stack([out.real, out.imag], axis=-1).tolist()
    return out.tolist()
