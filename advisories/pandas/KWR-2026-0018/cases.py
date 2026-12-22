"""pandas resample(...).interpolate(method='time') drops off-grid source observations
when upsampling, then interpolates from the wrong points (GH#21351)."""
from datetime import datetime, timedelta


def cases():
    return [
        ("21h series, 15h grid, linear values", True,
         {"start": "2016-08-28 00:00", "step_h": 21, "values": [0, 1, 2, 3, 4], "grid_h": 15}),
        ("21h series, 15h grid, non-linear values", True,
         {"start": "2016-08-28 00:00", "step_h": 21, "values": [0, 9, 9, 3, 9], "grid_h": 15}),
        ("20h series, 15h grid, non-linear values", True,
         {"start": "2016-08-28 00:00", "step_h": 20, "values": [0, 9, 9, 3, 9], "grid_h": 15}),
        ("15h series, 15h grid (aligned)", False,
         {"start": "2016-08-28 00:00", "step_h": 15, "values": [0, 9, 9, 3, 9], "grid_h": 15}),
        ("30h series, 15h grid (aligned)", False,
         {"start": "2016-08-28 00:00", "step_h": 30, "values": [0, 9, 9, 3, 9], "grid_h": 15}),
        ("10h series, 20h grid (downsampling, off-grid sources)", False,
         {"start": "2016-08-28 00:00", "step_h": 10, "values": [0, 9, 9, 3, 9], "grid_h": 20}),
    ]


def _times(p):
    t0 = datetime.strptime(p["start"], "%Y-%m-%d %H:%M")
    src = [t0 + timedelta(hours=p["step_h"] * i) for i in range(len(p["values"]))]
    last = src[-1]
    grid = []
    t = t0
    while t <= last:
        grid.append(t)
        t += timedelta(hours=p["grid_h"])
    return src, grid


def observed(p):
    import pandas as pd
    src, _ = _times(p)
    s = pd.Series(p["values"], index=pd.DatetimeIndex(src))
    out = s.resample("%dh" % p["grid_h"]).interpolate(method="time")
    return [float(v) for v in out.tolist()]


def expected(p):
    # pandas documents interpolate(method='time') as linear interpolation on the
    # timestamps of the (non-missing) points. The resample grid is a regular grid
    # starting at the first timestamp; every grid point between the first and last
    # original timestamp must be the time-weighted linear interpolation of the two
    # surrounding original points, and points outside that range take the nearest
    # original value (no extrapolation).
    src, grid = _times(p)
    vals = p["values"]
    out = []
    for t in grid:
        if t <= src[0]:
            out.append(float(vals[0]))
        elif t >= src[-1]:
            out.append(float(vals[-1]))
        else:
            for i in range(len(src) - 1):
                if src[i] <= t <= src[i + 1]:
                    frac = (t - src[i]).total_seconds() / (src[i + 1] - src[i]).total_seconds()
                    out.append(vals[i] + frac * (vals[i + 1] - vals[i]))
                    break
    return out
