"""pandas Resampler.interpolate drops off-grid source observations before interpolating
for DatetimeIndex and TimedeltaIndex (GH#21351)."""
from datetime import datetime, timedelta


def cases():
    return [
        ("21h series, 15h grid, linear values, method=time", True,
         {"start": "2016-08-28 00:00", "step_h": 21, "values": [0.0, 1.0, 2.0, 3.0, 4.0],
          "grid_h": 15, "method": "time", "kind": "series", "index_type": "datetime"}),
        ("21h series, 15h grid, non-linear, method=linear", True,
         {"start": "2016-08-28 00:00", "step_h": 21, "values": [0.0, 9.0, 9.0, 3.0, 9.0],
          "grid_h": 15, "method": "linear", "kind": "series", "index_type": "datetime"}),
        ("12h to 20h downsampling, off-grid, method=time", True,
         {"start": "2016-08-28 00:00", "step_h": 12, "values": [0.0, 9.0, 9.0, 3.0, 9.0],
          "grid_h": 20, "method": "time", "kind": "frame", "index_type": "datetime"}),
        ("15h series, 15h grid (aligned)", False,
         {"start": "2016-08-28 00:00", "step_h": 15, "values": [0.0, 9.0, 9.0, 3.0, 9.0],
          "grid_h": 15, "method": "time", "kind": "series", "index_type": "datetime"}),
        ("30h series, 15h grid (aligned)", False,
         {"start": "2016-08-28 00:00", "step_h": 30, "values": [0.0, 9.0, 9.0, 3.0, 9.0],
          "grid_h": 15, "method": "time", "kind": "series", "index_type": "datetime"}),
        ("10h series, 20h grid (downsampling, every grid point in source)", False,
         {"start": "2016-08-28 00:00", "step_h": 10, "values": [0.0, 9.0, 9.0, 3.0, 9.0],
          "grid_h": 20, "method": "time", "kind": "series", "index_type": "datetime"}),
    ]


def _times(p):
    t0 = datetime.strptime(p["start"], "%Y-%m-%d %H:%M")
    src = [t0 + timedelta(hours=p["step_h"] * i) for i in range(len(p["values"]))]
    last = src[-1]
    grid = []
    # For origin='start_day' (default in pandas for hour freq), start at midnight of t0.
    step_s = p["grid_h"] * 3600
    if p.get("index_type") == "timedelta":
        t = t0
    else:
        day0 = datetime(t0.year, t0.month, t0.day)
        offset_s = int((t0 - day0).total_seconds()) % step_s
        t = t0 - timedelta(seconds=offset_s)
    while t <= last:
        grid.append(t)
        t += timedelta(seconds=step_s)
    return src, grid


def _build(p, pd):
    src, _ = _times(p)
    if p.get("index_type") == "timedelta":
        idx = pd.TimedeltaIndex([t - src[0] for t in src])
    else:
        idx = pd.DatetimeIndex(src)
    s = pd.Series(p["values"], index=idx, dtype="float64")
    return s.to_frame("v") if p.get("kind") == "frame" else s


def observed(p):
    import pandas as pd

    obj = _build(p, pd)
    out = obj.resample("%dh" % p["grid_h"]).interpolate(method=p["method"])
    s = out["v"] if p.get("kind") == "frame" else out
    return [None if v != v else float(v) for v in s.tolist()]


def expected(p):
    # On pandas 3.0, 'time', 'index', and 'values' interpolate linearly by
    # timestamp, while 'linear' interpolates linearly by integer position over
    # the sorted union of the source and target grid timestamps.
    src, grid = _times(p)
    vals = p["values"]
    if p["method"] == "linear":
        val_by_t = {t: float(v) for t, v in zip(src, vals)}
        union = sorted(set(src) | set(grid))
        known = [(i, val_by_t[t]) for i, t in enumerate(union) if t in val_by_t]
        out_by_t = {}
        for i, t in enumerate(union):
            if t in val_by_t:
                out_by_t[t] = val_by_t[t]
            elif i < known[0][0]:
                out_by_t[t] = None
            elif i >= known[-1][0]:
                out_by_t[t] = known[-1][1]
            else:
                for (i0, v0), (i1, v1) in zip(known, known[1:]):
                    if i0 <= i <= i1:
                        out_by_t[t] = float(v0 + (i - i0) / (i1 - i0) * (v1 - v0))
                        break
        return [out_by_t[t] for t in grid]

    out = []
    for t in grid:
        if t < src[0]:
            out.append(None)
        elif t == src[0]:
            out.append(float(vals[0]))
        elif t >= src[-1]:
            out.append(float(vals[-1]))
        else:
            for i in range(len(src) - 1):
                if src[i] <= t <= src[i + 1]:
                    frac = (t - src[i]).total_seconds() / (src[i + 1] - src[i]).total_seconds()
                    out.append(float(vals[i] + frac * (vals[i + 1] - vals[i])))
                    break
    return out


def same(a, b):
    # Allow 1e-9 relative tolerance for float interpolation arithmetic.
    if len(a) != len(b):
        return False
    for x, y in zip(a, b):
        if x is None or y is None:
            if x != y:
                return False
        elif abs(x - y) > 1e-9 * max(1.0, abs(y)):
            return False
    return True
