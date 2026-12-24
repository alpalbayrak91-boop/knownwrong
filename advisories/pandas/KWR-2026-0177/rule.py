"""Condition and workaround for KWR-2026-0177."""
import datetime


def sample(rng):
    n = rng.choice([1, 2, 3, 4, 5])
    base = datetime.datetime(2013, 1, 1, 9, 0, 0)
    offsets = [0]
    for _ in range(n - 1):
        offsets.append(offsets[-1] + rng.choice([10, 20]))
    times = [(base + datetime.timedelta(seconds=o)).strftime("%Y-%m-%d %H:%M:%S") for o in offsets]
    values = [rng.randint(1, 15) for _ in range(n)]
    span = offsets[-1]
    seconds = rng.choice([
        max(10, span),
        max(10, span * 2),
        max(10, span * 2 + 20),
        max(10, span * 2 + 40),
    ])
    closed = rng.choice(["right", "left", "both", "neither"])
    agg = rng.choice(["sum", "count", "mean", "min", "max", "median"])
    container = rng.choice(["df", "series"])
    center = rng.choice([True, True, False])
    return {
        "times": times,
        "values": values,
        "seconds": seconds,
        "closed": closed,
        "agg": agg,
        "container": container,
        "center": center,
    }


def applies(p):
    if not p.get("center", True):
        return False
    times = [datetime.datetime.strptime(s, "%Y-%m-%d %H:%M:%S") for s in p["times"]]
    half = datetime.timedelta(seconds=p["seconds"]) / 2
    if not (times[0] + half > times[-1]):
        return False
    return len(times) >= 2 or p["closed"] in ("left", "neither")


def workaround(p):
    import pandas as pd

    idx = pd.to_datetime(p["times"])
    center = p.get("center", True)
    s = pd.Series(p["values"], index=idx, dtype=float)
    rolling = s.rolling(f"{p['seconds']}s", closed=p["closed"], center=center)
    result = getattr(rolling, p["agg"])().copy()

    half = pd.Timedelta(seconds=p["seconds"]) / 2
    lo, hi = idx[0] - half, idx[0] + half
    closed = p["closed"]
    mask_lo = idx >= lo if closed in ("left", "both") else idx > lo
    mask_hi = idx <= hi if closed in ("right", "both") else idx < hi
    first_slice = s[mask_lo & mask_hi]
    if len(first_slice) == 0:
        result.iloc[0] = float("nan")
    else:
        result.iloc[0] = getattr(first_slice, p["agg"])()

    return [None if pd.isna(v) else round(float(v), 6) for v in result.tolist()]
