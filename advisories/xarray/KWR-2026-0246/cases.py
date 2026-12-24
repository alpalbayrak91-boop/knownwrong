"""xarray DataArray.mean() overflows datetime64 when max - min exceeds int64 max."""


def cases():
    return [
        ("dt[ns]: span=106752 days (just over int64 limit)", True, {
            "dtype": "datetime64[ns]", "days": [-50000, 56752],
        }),
        ("dt[ns]: 3 skewed pts, span=120000d but small mean", True, {
            "dtype": "datetime64[ns]", "days": [-60000, -60000, 60000],
        }),
        ("dt[ns]: with NaT, span=120000d", True, {
            "dtype": "datetime64[ns]", "days": [-60000, None, 60000],
        }),
        ("dt[us]: span=110000000d (~301k years)", True, {
            "dtype": "datetime64[us]", "days": [-55000000, 55000000],
        }),
        ("dt[ns]: span=106751 days (just below int64 limit)", False, {
            "dtype": "datetime64[ns]", "days": [-50000, 56751],
        }),
        ("dt[ns]: 4 pts, each offset < limit, sum > limit", False, {
            "dtype": "datetime64[ns]", "days": [-40000, 50000, 50000, 50000],
        }),
        ("dt[us]: span=200000d (small in us)", False, {
            "dtype": "datetime64[us]", "days": [-100000, 100000],
        }),
        ("dt[ms]: span=200000d (small in ms)", False, {
            "dtype": "datetime64[ms]", "days": [-100000, 100000],
        }),
    ]


def _ticks_per_day(dtype):
    if dtype.endswith("[ns]"):
        return 86400 * (10 ** 9)
    if dtype.endswith("[us]"):
        return 86400 * (10 ** 6)
    return 86400 * (10 ** 3)


def observed(p):
    import numpy as np
    import xarray as xr

    dtype = p["dtype"]
    tpd = _ticks_per_day(dtype)
    nat_val = np.iinfo(np.int64).min
    ticks = [nat_val if d is None else d * tpd for d in p["days"]]
    arr = np.array(ticks, dtype="int64").view(dtype)
    da = xr.DataArray(arr, dims=["t"])
    res = da.mean().values
    if np.isnat(res):
        return None
    return round(int(res.view("int64")) / float(tpd), 2)


def expected(p):
    valid = [d for d in p["days"] if d is not None]
    return round(sum(valid) / float(len(valid)), 2)
