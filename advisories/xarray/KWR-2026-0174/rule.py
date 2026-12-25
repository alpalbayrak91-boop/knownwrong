"""Executable condition and workaround for KWR-2026-0174."""

_UNIT_ORDER = {"ns": 0, "us": 1, "ms": 2, "s": 3}


def sample(rng):
    api = rng.choice(["da.interp", "ds.interp", "da.interp_like", "ds.interp_like"])
    kind = rng.choice(["dt", "td"])
    method = rng.choice(["linear", "slinear", "nearest", "zero", "quadratic"])
    units = ["ns", "us", "ms", "s"]
    src_unit = rng.choice(units)
    tgt_unit = rng.choice(units)
    src_step_h = rng.choice([1, 2, 4, 6, 8, 12])
    max_h = 9 * src_step_h

    mode = rng.random()
    if mode < 0.08:
        tgt_offsets_h = [0]
    elif mode < 0.18:
        tgt_offsets_h = [max_h + src_step_h, max_h + 2 * src_step_h]
    elif mode < 0.28:
        tgt_offsets_h = [0, max_h, max_h + src_step_h]
    else:
        n_tgt = rng.randint(1, 4)
        tgt_offsets_h = sorted(rng.sample(range(1, max_h + 1), min(n_tgt, max_h)))

    return {
        "api": api,
        "kind": kind,
        "src_unit": src_unit,
        "tgt_unit": tgt_unit,
        "method": method,
        "src_step_h": src_step_h,
        "tgt_offsets_h": tgt_offsets_h,
    }


def applies(p):
    if _UNIT_ORDER[p["tgt_unit"]] >= _UNIT_ORDER[p["src_unit"]]:
        return False
    max_h = 9 * p["src_step_h"]
    return any(0 < h <= max_h for h in p["tgt_offsets_h"])


def workaround(p):
    import numpy as np
    import pandas as pd
    import xarray as xr

    api = p.get("api", "da.interp")
    kind = p.get("kind", "dt")
    method = p.get("method", "linear")

    if kind == "td":
        src = pd.TimedeltaIndex([
            pd.Timedelta(hours=i * p["src_step_h"]) for i in range(10)
        ]).as_unit(p["src_unit"])
        tgt = pd.TimedeltaIndex([
            pd.Timedelta(hours=h) for h in p["tgt_offsets_h"]
        ]).as_unit(p["tgt_unit"])
    else:
        origin = pd.Timestamp("2000-01-01")
        src = pd.DatetimeIndex([
            origin + pd.Timedelta(hours=i * p["src_step_h"]) for i in range(10)
        ]).as_unit(p["src_unit"])
        tgt = pd.DatetimeIndex([
            origin + pd.Timedelta(hours=h) for h in p["tgt_offsets_h"]
        ]).as_unit(p["tgt_unit"])

    da = xr.DataArray(np.arange(10.0), coords={"time": src}, dims="time")
    da = da.assign_coords(time=da.time.astype(tgt.dtype))
    if api == "da.interp":
        res = da.interp(time=tgt, method=method)
    elif api == "ds.interp":
        res = xr.Dataset({"v": da}).interp(time=tgt, method=method)["v"]
    elif api == "da.interp_like":
        other = xr.DataArray(np.zeros(len(tgt)), coords={"time": tgt}, dims="time")
        res = da.interp_like(other, method=method)
    else:
        other = xr.DataArray(np.zeros(len(tgt)), coords={"time": tgt}, dims="time")
        res = xr.Dataset({"v": da}).interp_like(other, method=method)["v"]

    return [None if np.isnan(v) else round(float(v), 6) for v in res.values]
