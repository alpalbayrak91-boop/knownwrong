import random

DTYPES = [
    "int64", "int64", "int64",
    "datetime64[ns]", "datetime64[ns]", "datetime64[us]",
    "timedelta64[ns]", "timedelta64[ns]",
    "uint64", "int32", "int16", "uint32", "float64",
]


def sample(rng: random.Random):
    dtype = rng.choice(DTYPES)
    n = rng.choice([2, 3, 4, 5, 8, 20, 100, 365])
    num = rng.choice([1, 2, 3, 4, 7, 20, 100, 293, 294, 365, 700])
    if dtype == "int16":
        dt = rng.randint(-100, 100) or 1
        t0 = rng.randint(-500, 500)
    elif dtype == "int32":
        dt = rng.choice([1, 7, 10 ** 3, 10 ** 6, -10 ** 5])
        t0 = rng.randint(-10 ** 8, 10 ** 8)
    elif dtype == "uint32":
        dt = rng.choice([1, 10 ** 3, 10 ** 6])
        t0 = rng.randint(0, 10 ** 8)
    elif dtype == "uint64":
        dt = rng.choice([10, 10 ** 9, 86400 * 10 ** 9, 10 ** 17, 10 ** 18])
        t0 = rng.choice([0, 10 ** 12, 10 ** 17])
    elif dtype in ("int64", "timedelta64[ns]") and rng.random() < 0.14:
        # Exact -2**63 boundary: fits in int64, becomes NaT in timedelta64[ns].
        t0, dt, n, num = 0, -(1 << 61), 2, 3
    else:
        dt = rng.choice([86400 * 10 ** 9, 10 ** 15, 10 ** 16, 10 ** 17, 5 * 10 ** 17, 10 ** 18, 10 ** 9])
        dt = int(dt * rng.choice([1, 1, 2, 3])) * rng.choice([1, 1, -1])
        t0 = rng.choice([0, 1672531200 * 10 ** 9, -10 ** 16, 123456789 * 10 ** 6])
        if rng.random() < 0.7:
            want = int(rng.uniform(0.5, 2.2) * (2 ** 63) / (abs(dt) * n)) + 1
            if 2 <= want <= 1200:
                num = want

    last = t0 + (n - 1) * dt
    if dtype == "int16" and not (-32768 <= min(t0, last) and max(t0, last) <= 32767):
        return sample(rng)
    if dtype == "int32" and not (-(1 << 31) <= min(t0, last) and max(t0, last) <= (1 << 31) - 1):
        return sample(rng)
    if dtype == "uint32" and not (0 <= min(t0, last) and max(t0, last) <= (1 << 32) - 1):
        return sample(rng)
    if dtype == "uint64" and not (0 <= min(t0, last) and max(t0, last) <= (1 << 64) - 1):
        return sample(rng)
    if dtype not in ("int16", "int32", "uint32", "uint64", "float64"):
        if min(t0, last) < -(1 << 62) or max(t0, last) > (1 << 62):
            return sample(rng)

    p = {"dtype": dtype, "t0": t0, "dt": dt, "n": n, "num": num}
    if rng.random() < 0.25:
        p["window"] = "hann"
    if rng.random() < 0.2:
        p["domain"] = "freq"
    if rng.random() < 0.35:
        p["ndim"] = 2
    return p


def applies(p):
    dt_name = p["dtype"]
    if dt_name in ("float64", "float32", "uint64") or p["num"] <= 1:
        return False
    prod = (p["num"] - 1) * p["dt"] * p["n"]
    if dt_name.startswith("datetime64") or dt_name.startswith("timedelta64"):
        return prod > (1 << 63) - 1 or prod <= -(1 << 63)
    return prod > (1 << 63) - 1 or prod < -(1 << 63)


def workaround(p):
    import numpy as np
    from scipy.signal import resample

    vals_list = [p["t0"] + i * p["dt"] for i in range(p["n"])]
    t = np.array(vals_list, dtype=np.uint64 if p["dtype"] == "uint64" else np.int64)
    x = np.arange(p["n"], dtype=float)
    axis = -1 if p.get("ndim") == 2 else 0
    if p.get("ndim") == 2:
        x = np.stack([x, x[::-1]], axis=0)
    kw = {}
    if p.get("window"):
        kw["window"] = p["window"]
    if p.get("domain") == "freq":
        kw["domain"] = "freq"
        x = x + 0j
    resample(x, p["num"], axis=axis, **kw)
    nx = x.shape[axis]
    grid = float(int(t[0])) + float(int(t[1]) - int(t[0])) * (nx / p["num"]) * np.arange(p["num"])
    is_time = p["dtype"].startswith("datetime64") or p["dtype"].startswith("timedelta64")
    tolerance = p["num"] + 1.0 if is_time else 0.0
    return [[float(v) for v in grid.tolist()], tolerance]
