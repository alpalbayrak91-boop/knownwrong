import random

BOUNDS = {
    "int8": (-128, 127),
    "uint8": (0, 255),
    "int16": (-32768, 32767),
    "uint16": (0, 65535),
    "int32": (-2147483648, 2147483647),
    "uint32": (0, 4294967295),
    "bool": (0, 1),
}


def sample(rng: random.Random):
    dtype = rng.choice(["int8", "uint8", "int16", "uint16", "int32", "uint32", "bool", "float64"])
    mode = rng.choice(["list", "list", "list", "scalar", "none"])
    n = rng.randint(1, 6)
    if dtype == "bool":
        vals = [rng.choice([0, 1]) for _ in range(n)]
    elif dtype == "float64":
        vals = [float(rng.randint(-100, 100)) for _ in range(n)]
    else:
        lo, hi = BOUNDS[dtype]
        span = hi - lo
        # Mix small values and values near the half-range boundary.
        if rng.random() < 0.7:
            mid = (lo + hi) // 2
            vals = [rng.randint(max(lo, lo + span // 6), min(hi, hi - span // 6)) for _ in range(n)]
            if rng.random() < 0.3 and dtype.startswith("int"):
                vals = [rng.choice([mid // 2 - 1, mid // 2, mid // 2 + 1, -(hi // 2) - 2, (hi // 2) + 2]) for _ in range(n)]
        else:
            vals = [rng.randint(lo, hi) for _ in range(n)]
    return {"values": vals, "dtype": dtype, "index_mode": mode}


def applies(p):
    if p["index_mode"] != "list" or p["dtype"] == "float64":
        return False
    vals = sorted(int(v) for v in p["values"])
    n = len(vals)
    lo = vals[(n - 1) // 2]
    hi = vals[n // 2]
    s = lo + hi
    if p["dtype"] == "bool":
        return s == 2
    bmin, bmax = BOUNDS[p["dtype"]]
    return s < bmin or s > bmax


def workaround(p):
    import numpy as np
    import scipy.ndimage as ndi

    arr = np.asarray(p["values"], dtype=p["dtype"]).astype(float)
    mode = p["index_mode"]
    if mode == "none":
        return float(ndi.median(arr))
    labels = np.ones(arr.shape, dtype=int)
    if mode == "scalar":
        return float(ndi.median(arr, labels=labels, index=1))
    return float(ndi.median(arr, labels=labels, index=[1])[0])
