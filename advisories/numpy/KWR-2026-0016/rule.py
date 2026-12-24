import math
import random


def _is_valid(v):
    if isinstance(v, complex):
        return (v.imag == 0.0) and (v.real == 0.0 or v.real == 1.0) and not math.isnan(v.real)
    return (v == 0 or v == 1) and not math.isnan(v)


def sample(rng: random.Random):
    dt = rng.choice(["float64", "float32", "float16", "int64", "int32", "uint8", "complex128", "complex64"])
    n = rng.choice([1, 2, 3])
    make_valid = rng.random() < 0.5
    if dt.startswith("complex"):
        pool = [0 + 0j, 1 + 0j] if make_valid else [0 + 0j, 1 + 0j, 2 + 0j, 1 + 1j, 0 + 1j, complex(float("nan"), 0)]
    elif dt.startswith("uint"):
        pool = [0, 1] if make_valid else [0, 1, 2, 5, 255]
    elif dt.startswith("int"):
        pool = [0, 1] if make_valid else [0, 1, -1, 2, -5]
    else:
        pool = [0.0, 1.0] if make_valid else [0.0, 1.0, 0.5, 2.3, -1.0, float("nan"), float("inf")]
    vals = [rng.choice(pool) for _ in range(n)]
    unaligned = rng.choice([False, False, True])
    return {"values": vals, "dtype": dt, "unaligned": unaligned}


def applies(p):
    return any(not _is_valid(v) for v in p["values"])


def workaround(p):
    import numpy as np

    dt = getattr(np, p["dtype"])
    x = np.array(p["values"], dtype=dt)
    if not np.all((x == 0) | (x == 1)):
        return "ValueError"
    y = x.astype(np.bool_, casting="unsafe")
    back = y.astype(x.dtype)
    if p["dtype"].startswith("complex"):
        return [complex(v) for v in back.tolist()]
    return [float(v) for v in back.tolist()]
