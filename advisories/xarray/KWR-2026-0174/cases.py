"""xarray interp mixes datetime64 units when the target is finer than the coordinate."""


def cases():
    return [
        ("us coord, ns target", True,
         {"src_unit": "us", "tgt_unit": "ns", "src_step_h": 6, "tgt_offsets_h": [3, 15, 27]}),
        ("ms coord, us target", True,
         {"src_unit": "ms", "tgt_unit": "us", "src_step_h": 6, "tgt_offsets_h": [3, 15, 27]}),
        ("s coord, ms target", True,
         {"src_unit": "s", "tgt_unit": "ms", "src_step_h": 6, "tgt_offsets_h": [3, 15, 27]}),
        ("us coord, us target (same unit)", False,
         {"src_unit": "us", "tgt_unit": "us", "src_step_h": 6, "tgt_offsets_h": [3, 15, 27]}),
        ("ns coord, us target (coarser target)", False,
         {"src_unit": "ns", "tgt_unit": "us", "src_step_h": 6, "tgt_offsets_h": [3, 15, 27]}),
        ("ms coord, ms target (same unit)", False,
         {"src_unit": "ms", "tgt_unit": "ms", "src_step_h": 6, "tgt_offsets_h": [3, 15, 27]}),
    ]


def observed(p):
    import numpy as np
    import pandas as pd
    import xarray as xr

    origin = pd.Timestamp("2000-01-01")
    src = pd.DatetimeIndex([
        origin + pd.Timedelta(hours=i * p["src_step_h"]) for i in range(10)
    ]).as_unit(p["src_unit"])
    tgt = pd.DatetimeIndex([
        origin + pd.Timedelta(hours=h) for h in p["tgt_offsets_h"]
    ]).as_unit(p["tgt_unit"])
    da = xr.DataArray(np.arange(10.0), coords={"time": src}, dims="time")
    return [float(v) for v in da.interp(time=tgt, method="linear").values]


def expected(p):
    # Values 0..9 are sampled at equal time steps. For each target, find the
    # surrounding sample index and linearly interpolate using elapsed time.
    # Storage units cannot affect these elapsed times or the interpolated values.
    step_ns = p["src_step_h"] * 3600 * 10 ** 9
    out = []
    for off_h in p["tgt_offsets_h"]:
        t_ns = off_h * 3600 * 10 ** 9
        i = t_ns // step_ns
        frac = (t_ns - i * step_ns) / step_ns
        out.append(i + frac)
    return out
