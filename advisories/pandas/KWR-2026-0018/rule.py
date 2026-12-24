from datetime import datetime, timedelta
import random


def sample(rng: random.Random):
    n = rng.randint(3, 6)
    step_h = rng.choice([5, 7, 10, 12, 15, 20, 21, 30])
    grid_h = rng.choice([4, 6, 10, 12, 15, 20])
    start_h = rng.choice([0, 0, 3, 7, 11, 15])
    vals = [float(rng.choice([0, 2, 5, 7, 9, 13])) for _ in range(n)]
    if len(set(vals)) == 1:
        vals[-1] += 4.0
    return {
        "start": f"2016-08-28 {start_h:02d}:00",
        "step_h": step_h,
        "values": vals,
        "grid_h": grid_h,
        "method": rng.choice(["time", "linear", "index", "values"]),
        "kind": rng.choice(["series", "frame"]),
        "index_type": rng.choice(["datetime", "datetime", "timedelta"]),
    }


def applies(p):
    # Bug triggers when at least one source point is off-grid AND at least one
    # target grid point is missing from the source index, accounting for start
    # hour alignment (origin='start_day' for DatetimeIndex vs t0 for TimedeltaIndex).
    t0 = datetime.strptime(p["start"], "%Y-%m-%d %H:%M")
    src = [t0 + timedelta(hours=p["step_h"] * i) for i in range(len(p["values"]))]
    last = src[-1]
    step_s = p["grid_h"] * 3600
    if p.get("index_type") == "timedelta":
        t = t0
    else:
        day0 = datetime(t0.year, t0.month, t0.day)
        offset_s = int((t0 - day0).total_seconds()) % step_s
        t = t0 - timedelta(seconds=offset_s)
    grid = []
    while t <= last:
        grid.append(t)
        t += timedelta(seconds=step_s)
    src_set = set(src)
    grid_set = set(grid)
    return bool(src_set - grid_set) and bool(grid_set - src_set)


def workaround(p):
    import pandas as pd

    t0 = datetime.strptime(p["start"], "%Y-%m-%d %H:%M")
    src = [t0 + timedelta(hours=p["step_h"] * i) for i in range(len(p["values"]))]
    if p.get("index_type") == "timedelta":
        idx = pd.TimedeltaIndex([t - src[0] for t in src])
        s = pd.Series(p["values"], index=idx, dtype="float64")
        obj = s.to_frame("v") if p.get("kind") == "frame" else s
        grid = pd.timedelta_range(start=idx[0], end=idx[-1], freq="%dh" % p["grid_h"])
    else:
        idx = pd.DatetimeIndex(src)
        s = pd.Series(p["values"], index=idx, dtype="float64")
        obj = s.to_frame("v") if p.get("kind") == "frame" else s
        grid = obj.resample("%dh" % p["grid_h"]).asfreq().index
    union = obj.index.union(grid)
    out = obj.reindex(union).interpolate(method=p["method"]).loc[grid]
    ser = out["v"] if p.get("kind") == "frame" else out
    return [None if v != v else float(v) for v in ser.tolist()]
