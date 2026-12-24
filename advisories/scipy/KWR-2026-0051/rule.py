import random

BOUNDS = {
    "int8": (-128, 127),
    "uint8": (0, 255),
    "int16": (-32768, 32767),
    "uint16": (0, 65535),
    "int32": (-2147483648, 2147483647),
    "uint32": (0, 4294967295),
    "int64": (-9223372036854775808, 9223372036854775807),
    "uint64": (0, 18446744073709551615),
    "bool": (0, 1),
}

SEQ_MODES = ("list", "tuple", "ndarray", "range")


def _draw_group(rng: random.Random, dtype: str):
    n = rng.randint(1, 7)
    if dtype == "bool":
        return [rng.choice([0, 1]) for _ in range(n)]
    if dtype in ("float32", "float64"):
        return [rng.randint(-500, 500) for _ in range(n)]
    if dtype == "int64":
        step = 1 << 20
        pool = [
            -6 * (1 << 60), -4 * (1 << 60) - step, -4 * (1 << 60), -4 * (1 << 60) + step,
            -100, -1, 0, 1, 65, 70,
            4 * (1 << 60) - step, 4 * (1 << 60), 4 * (1 << 60) + step, 6 * (1 << 60),
        ]
        return [rng.choice(pool) for _ in range(n)]
    if dtype == "uint64":
        step = 1 << 20
        pool = [
            0, 1, 100, 200,
            (1 << 63) - step, (1 << 63), (1 << 63) + step, 3 * (1 << 62),
        ]
        return [rng.choice(pool) for _ in range(n)]
    lo, hi = BOUNDS[dtype]
    half_hi = hi // 2
    half_lo = lo // 2
    kind = rng.choice(["random", "high_boundary", "low_boundary", "small"])
    if kind == "high_boundary":
        return [rng.randint(max(lo, half_hi - 5), hi) for _ in range(n)]
    if kind == "low_boundary" and lo < 0:
        return [rng.randint(lo, min(hi, half_lo + 5)) for _ in range(n)]
    if kind == "small":
        return [rng.randint(max(lo, -30), min(hi, 30)) for _ in range(n)]
    return [rng.randint(lo, hi) for _ in range(n)]


def sample(rng: random.Random):
    dtype = rng.choice([
        "bool", "int8", "uint8", "int16", "uint16",
        "int32", "uint32", "int64", "uint64",
        "float32", "float64",
    ])
    mode = rng.choice(["list", "tuple", "ndarray", "range", "scalar", "labels_none", "none"])
    if mode in SEQ_MODES and rng.random() < 0.35:
        groups = [_draw_group(rng, dtype) for _ in range(rng.randint(2, 3))]
        return {"values": groups[0], "groups": groups, "dtype": dtype, "index_mode": mode}
    vals = _draw_group(rng, dtype)
    return {"values": vals, "dtype": dtype, "index_mode": mode}


def _group_overflows(vals, dtype: str) -> bool:
    svals = sorted(int(v) for v in vals)
    n = len(svals)
    s = svals[(n - 1) // 2] + svals[n // 2]
    if dtype == "bool":
        return s == 2
    bmin, bmax = BOUNDS[dtype]
    return s < bmin or s > bmax


def applies(p):
    mode = p.get("index_mode", "list" if p.get("use_labels", True) else "none")
    dtype = p["dtype"]
    if mode not in SEQ_MODES or dtype not in BOUNDS:
        return False
    groups = p["groups"] if "groups" in p else [p["values"]]
    return any(_group_overflows(g, dtype) for g in groups)


def workaround(p):
    import numpy as np
    import scipy.ndimage as ndi

    groups = p["groups"] if "groups" in p else [p["values"]]
    flat = [v for g in groups for v in g]
    arr = np.asarray(flat, dtype=p["dtype"]).astype(float)
    mode = p.get("index_mode", "list" if p.get("use_labels", True) else "none")
    if mode == "none":
        return [float(ndi.median(arr))]
    if mode == "labels_none":
        return [float(ndi.median(arr, labels=None, index=[1]))]
    labels = np.asarray([idx for idx, g in enumerate(groups, 1) for _ in g], dtype=int)
    if mode == "scalar":
        return [float(ndi.median(arr, labels=labels, index=1))]
    ids = list(range(1, len(groups) + 1))
    index = tuple(ids) if mode == "tuple" else (
        np.asarray(ids, dtype=int) if mode == "ndarray" else (
            range(1, len(groups) + 1) if mode == "range" else ids
        )
    )
    res = ndi.median(arr, labels=labels, index=index)
    return [float(v) for v in np.atleast_1d(res).tolist()]
