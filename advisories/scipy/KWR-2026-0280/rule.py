import random

DTYPES = ["int64", "int64", "int64", "datetime64[ns]", "datetime64[ns]", "datetime64[us]", "int32", "int16", "float64"]


def sample(rng: random.Random):
    dtype = rng.choice(DTYPES)
    n = rng.choice([2, 3, 4, 5, 8, 20, 100, 365])
    num = rng.choice([1, 2, 3, 4, 5, 7, 20, 100, 365, 700])
    if dtype == "int16":
        dt = rng.randint(-100, 100) or 1
        t0 = rng.randint(-500, 500)
    elif dtype == "int32":
        dt = rng.choice([1, 7, 10 ** 3, 10 ** 6, -10 ** 5])
        t0 = rng.randint(-10 ** 8, 10 ** 8)
    else:
        # steps from a nanosecond to centuries; sizes of the product near 2**63 are over-represented
        dt = rng.choice([1, 10 ** 3, 10 ** 9, 86400 * 10 ** 9, 10 ** 15, 10 ** 17, 10 ** 18, 3 * 10 ** 18])
        dt = int(dt * rng.choice([1, 1, 2, 3, 5, 7]) // rng.choice([1, 1, 2, 3]))
        dt = max(dt, 1) * rng.choice([1, 1, 1, -1])
        t0 = rng.choice([0, 1672531200 * 10 ** 9, -10 ** 17, 123456789 * 10 ** 6, rng.randint(0, 10 ** 12)])
    if rng.random() < 0.6 and dtype not in ("int16", "int32"):
        # put the product near 2**63, on either side of it
        want = int(rng.uniform(0.5, 2.0) * 2 ** 63 / (abs(dt) * n)) + 1
        if 1 <= want <= 5000:
            num = want
    last = t0 + (n - 1) * dt
    if dtype.startswith("int") and dtype != "int64":
        bits = int(dtype[3:])
        if not (-2 ** (bits - 1) <= t0 <= last < 2 ** (bits - 1) and -2 ** (bits - 1) <= min(t0, last)):
            return sample(rng)
    if abs(last) > 2 ** 62 or abs(t0) > 2 ** 62:                  # the times themselves must fit
        return sample(rng)
    p = {"dtype": dtype, "t0": t0, "dt": dt, "n": n, "num": num}
    if rng.random() < 0.2:
        p["window"] = "hann"
    if rng.random() < 0.15:
        p["domain"] = "freq"
    if rng.random() < 0.15:
        p["ndim"] = 2
    return p


def applies(p):
    # integer or datetime t, and the integer product behind the returned times is too big for 64 bits
    return p["dtype"] != "float64" and (p["num"] - 1) * abs(p["dt"]) * p["n"] > 2 ** 63 - 1


def workaround(p):
    import numpy as np
    from scipy.signal import resample

    t = np.array([p["t0"] + i * p["dt"] for i in range(p["n"])], dtype=np.int64)
    x = np.arange(p["n"], dtype=float)
    if p.get("ndim") == 2:
        x = np.stack([x, x[::-1]], axis=0)
    kw = {}
    if p.get("window"):
        kw["window"] = p["window"]
    if p.get("domain") == "freq":
        kw["domain"] = "freq"
        x = x + 0j
    resample(x, p["num"], axis=-1 if p.get("ndim") == 2 else 0, **kw)       # the resampled values, without t
    # the grid in floating point, from the first two times as plain integers
    grid = float(int(t[0])) + float(int(t[1]) - int(t[0])) * (p["n"] / p["num"]) * np.arange(p["num"])
    tolerance = p["num"] + 1.0 if p["dtype"].startswith("datetime64") else 0.0
    return [[float(v) for v in grid.tolist()], tolerance]
