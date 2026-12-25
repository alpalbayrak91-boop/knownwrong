"""xarray interp/interp_like mixes datetime64/timedelta64 units when target is finer."""
import math


def cases():
    return [
        ("da.interp: dt us->ns linear", True, {
            "api": "da.interp", "kind": "dt", "src_unit": "us", "tgt_unit": "ns",
            "method": "linear", "src_step_h": 6, "tgt_offsets_h": [3, 15, 27],
        }),
        ("ds.interp: dt ms->us linear", True, {
            "api": "ds.interp", "kind": "dt", "src_unit": "ms", "tgt_unit": "us",
            "method": "linear", "src_step_h": 6, "tgt_offsets_h": [3, 15, 27],
        }),
        ("da.interp_like: dt s->ms nearest", True, {
            "api": "da.interp_like", "kind": "dt", "src_unit": "s", "tgt_unit": "ms",
            "method": "nearest", "src_step_h": 6, "tgt_offsets_h": [4, 16, 28],
        }),
        ("ds.interp_like: td us->ns linear", True, {
            "api": "ds.interp_like", "kind": "td", "src_unit": "us", "tgt_unit": "ns",
            "method": "linear", "src_step_h": 6, "tgt_offsets_h": [3, 15, 27],
        }),
        ("da.interp: dt us->us (same unit)", False, {
            "api": "da.interp", "kind": "dt", "src_unit": "us", "tgt_unit": "us",
            "method": "linear", "src_step_h": 6, "tgt_offsets_h": [3, 15, 27],
        }),
        ("da.interp: dt ns->us (coarser target)", False, {
            "api": "da.interp", "kind": "dt", "src_unit": "ns", "tgt_unit": "us",
            "method": "linear", "src_step_h": 6, "tgt_offsets_h": [3, 15, 27],
        }),
        ("ds.interp_like: td ms->s (coarser target)", False, {
            "api": "ds.interp_like", "kind": "td", "src_unit": "ms", "tgt_unit": "s",
            "method": "linear", "src_step_h": 6, "tgt_offsets_h": [3, 15, 27],
        }),
        ("da.interp: dt us->ns target at xmin only", False, {
            "api": "da.interp", "kind": "dt", "src_unit": "us", "tgt_unit": "ns",
            "method": "linear", "src_step_h": 6, "tgt_offsets_h": [0],
        }),
    ]


def observed(p):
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


def expected(p):
    step = float(p["src_step_h"])
    max_h = 9.0 * step
    method = p.get("method", "linear")
    out = []
    for off_h in p["tgt_offsets_h"]:
        if off_h < 0 or off_h > max_h:
            out.append(None)
            continue
        pos = float(off_h) / step
        if method == "nearest":
            idx = int(math.ceil(pos - 0.5))
            out.append(round(float(idx), 6))
        elif method == "zero":
            out.append(round(float(int(pos)), 6))
        else:
            out.append(round(pos, 6))
    return out
