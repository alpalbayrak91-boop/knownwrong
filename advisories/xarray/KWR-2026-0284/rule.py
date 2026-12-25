"""Executable condition and workaround for KWR-2026-0284."""


def sample(rng):
    api = rng.choice(["da", "ds", "da_2d"])
    op = rng.choice(["argmax", "argmin"])
    use_bottleneck = rng.random() < 0.75

    kind = rng.choice(["general", "general", "ties", "w1", "midpoint"])
    if kind == "w1":
        window = 1
        n = rng.randint(4, 8)
        values = [float(v) for v in rng.sample(range(20), n)]
        center = rng.choice([False, True])
        min_periods = None
    elif kind == "midpoint":
        window = 3
        a, b = rng.sample(range(1, 10), 2)
        mid = 20.0 if op == "argmax" else -20.0
        values = [float(a), mid, float(b)]
        center = rng.choice([False, True])
        min_periods = 3
    elif kind == "ties":
        window = rng.choice([2, 3, 4])
        n = rng.randint(window, window + 5)
        values = [float(rng.randint(0, 2)) for _ in range(n)]
        center = rng.choice([False, True])
        min_periods = rng.choice([None, 1, window])
    else:
        window = rng.choice([2, 3, 4, 5])
        n = rng.randint(window, window + 5)
        values = [float(v) for v in rng.sample(range(50), n)]
        if rng.random() < 0.3:
            for _ in range(rng.randint(1, max(1, n // 3))):
                values[rng.randrange(n)] = None
        center = rng.choice([False, True])
        min_periods = rng.choice([None, None, 1, max(1, window - 1)])

    return {
        "api": api,
        "values": values,
        "window": window,
        "op": op,
        "center": center,
        "min_periods": min_periods,
        "use_bottleneck": use_bottleneck,
    }


def applies(p):
    if not p["use_bottleneck"]:
        return False
    w = p["window"]
    if w < 2:
        return False
    vals = p["values"]
    n = len(vals)
    center = p.get("center", False)
    mp = w if p.get("min_periods") is None else p["min_periods"]
    op = p["op"]

    for i in range(n):
        start = i - (w // 2) if center else i - w + 1
        valid = []
        for j in range(w):
            idx = start + j
            if 0 <= idx < n and vals[idx] is not None:
                valid.append((vals[idx], j))
        if len(valid) < mp:
            continue
        best = max(v for v, _ in valid) if op == "argmax" else min(v for v, _ in valid)
        best_positions = [j for v, j in valid if v == best]
        # Bottleneck picks the rightmost tied extreme and mirrors it in affected releases.
        mirrored = w - 1 - best_positions[-1]
        if mirrored not in best_positions:
            return True
    return False


def workaround(p):
    import numpy as np
    import xarray as xr

    arr = np.array([np.nan if v is None else float(v) for v in p["values"]], dtype=float)
    api = p.get("api", "da")
    w = p["window"]
    center = p.get("center", False)
    mp = p.get("min_periods", None)

    with xr.set_options(use_bottleneck=False):
        if api == "da_2d":
            da = xr.DataArray(np.vstack([arr, arr]), dims=("y", "time"))
            rolled = da.rolling(time=w, min_periods=mp, center=center)
            res = getattr(rolled, p["op"])().isel(y=0)
        elif api == "ds":
            da = xr.DataArray(arr, dims="time")
            rolled = xr.Dataset({"a": da}).rolling(time=w, min_periods=mp, center=center)
            res = getattr(rolled, p["op"])()["a"]
        else:
            da = xr.DataArray(arr, dims="time")
            rolled = da.rolling(time=w, min_periods=mp, center=center)
            res = getattr(rolled, p["op"])()
    return [(-1 if v != v else int(v)) for v in res.values.tolist()]
