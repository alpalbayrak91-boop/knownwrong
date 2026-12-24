import random


def sample(rng: random.Random):
    unit = rng.choice(["s", "ms", "us", "ns", "ns"])
    kind = rng.choice(["datetime", "timedelta", "on_col"])
    n = rng.randint(1, 6)
    offsets = [0]
    for _ in range(n - 1):
        offsets.append(offsets[-1] + rng.randint(1, 3))
    values = [rng.randint(1, 9) for _ in range(n)]
    window = rng.choice(["1s", "2s", "3s", "20s", 2])
    closed = rng.choice(["right", "right", "left", "both", "neither"])
    if isinstance(window, int):
        closed = "right"
    return {
        "unit": unit,
        "kind": kind,
        "offsets": offsets,
        "values": values,
        "window": window,
        "closed": closed,
    }


def applies(p):
    if p["unit"] == "ns":
        return False
    w = p["window"]
    if isinstance(w, int):
        return False
    offsets = p["offsets"]
    if len(offsets) < 2:
        return False
    width = int(w.rstrip("s"))
    span = offsets[-1] - offsets[0]
    closed = p["closed"]
    if closed in ("right", "neither"):
        return span >= width
    return span > width


def workaround(p):
    import pandas as pd

    base = pd.Timestamp("2023-01-01 09:00:00")
    if p["kind"] == "timedelta":
        idx = pd.to_timedelta(p["offsets"], unit="s").as_unit(p["unit"]).as_unit("ns")
        s = pd.Series(p["values"], index=idx, dtype="float64")
        res = s.rolling(p["window"], closed=p["closed"]).sum()
    elif p["kind"] == "on_col":
        idx = pd.DatetimeIndex([base + pd.Timedelta(seconds=t) for t in p["offsets"]]).as_unit(p["unit"]).as_unit("ns")
        df = pd.DataFrame({"t": idx, "v": p["values"]})
        res = df.rolling(p["window"], on="t", closed=p["closed"]).sum()["v"]
    else:
        idx = pd.DatetimeIndex([base + pd.Timedelta(seconds=t) for t in p["offsets"]]).as_unit(p["unit"]).as_unit("ns")
        s = pd.Series(p["values"], index=idx, dtype="float64")
        res = s.rolling(p["window"], closed=p["closed"]).sum()
    return [None if pd.isna(v) else float(v) for v in res.tolist()]
