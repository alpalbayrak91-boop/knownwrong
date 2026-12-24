"""Executable condition and workaround for KWR-2026-0246."""


def _ticks_per_day(dtype):
    if dtype.endswith("[ns]"):
        return 86400 * (10 ** 9)
    if dtype.endswith("[us]"):
        return 86400 * (10 ** 6)
    return 86400 * (10 ** 3)


def sample(rng):
    dtype = rng.choice(["datetime64[ns]", "datetime64[us]", "datetime64[ms]"])
    tpd = _ticks_per_day(dtype)
    max_half = ((1 << 63) - 1) // tpd - 5
    n = rng.choice([2, 3, 4, 5])
    want_overflow = rng.choice([True, False])

    if want_overflow:
        lo = -rng.randint(int(max_half * 0.55), int(max_half * 0.95))
        hi = rng.randint(max_half + 10 + lo, int(max_half * 0.95))
    else:
        lo = -rng.randint(int(max_half * 0.1), int(max_half * 0.6))
        hi = rng.randint(lo + 100, min(int(max_half * 0.95), lo + max_half - 10))

    days = [lo, hi]
    for _ in range(n - 2):
        days.append(rng.randint(lo, hi))
    if rng.random() < 0.25:
        days.append(None)
    rng.shuffle(days)
    return {"dtype": dtype, "days": days}


def applies(p):
    tpd = _ticks_per_day(p["dtype"])
    valid = [d for d in p["days"] if d is not None]
    if len(valid) < 2:
        return False
    return (max(valid) - min(valid)) * tpd > (1 << 63) - 1


def workaround(p):
    import numpy as np
    import xarray as xr

    dtype = p["dtype"]
    tpd = _ticks_per_day(dtype)
    nat_val = np.iinfo(np.int64).min
    ticks = [nat_val if d is None else d * tpd for d in p["days"]]
    arr = np.array(ticks, dtype="int64").view(dtype)
    da = xr.DataArray(arr, dims=["t"])
    vals = da.values
    mask = ~np.isnat(vals)
    ints = [int(v) for v in vals[mask].view("int64")]
    mean_tick = sum(ints) // len(ints)
    res = np.array(mean_tick, dtype="int64").view(dtype)
    return round(int(res.view("int64")) / float(tpd), 2)
