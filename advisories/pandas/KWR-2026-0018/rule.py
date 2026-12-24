import random


def sample(rng: random.Random):
    n = rng.randint(3, 6)
    step_h = rng.choice([10, 12, 15, 20, 21, 30])
    grid_h = rng.choice([10, 12, 15, 20])
    vals = [float(rng.choice([0, 2, 5, 7, 9, 13])) for _ in range(n)]
    if len(set(vals)) == 1:
        vals[-1] += 4.0
    return {
        "start": "2016-08-28 00:00",
        "step_h": step_h,
        "values": vals,
        "grid_h": grid_h,
        "method": rng.choice(["time", "linear", "index", "values"]),
        "kind": rng.choice(["series", "frame"]),
        "index_type": rng.choice(["datetime", "datetime", "timedelta"]),
    }


def applies(p):
    # Bug triggers when at least one source point is off-grid AND at least one
    # target grid point is missing from the source index.
    step_h, grid_h, n = p["step_h"], p["grid_h"], len(p["values"])
    src = {i * step_h for i in range(n)}
    last = (n - 1) * step_h
    grid = set(range(0, last + 1, grid_h))
    return bool(src - grid) and bool(grid - src)


def workaround(p):
    import pandas as pd
    from datetime import datetime, timedelta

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
