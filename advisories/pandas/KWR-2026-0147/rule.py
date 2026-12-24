import datetime
import random
import re


def _to_ns(cell, dtype):
    if dtype.startswith("datetime64"):
        date_part, _, frac = cell.partition(".")
        t = datetime.datetime.strptime(date_part, "%Y-%m-%d %H:%M:%S")
        seconds = int((t - datetime.datetime(1970, 1, 1)).total_seconds())
        return seconds * 10 ** 9 + int(frac.ljust(9, "0")[:9])
    m = re.match(r"^(-?\d+) days (\d{2}):(\d{2}):(\d{2})(?:\.(\d+))?$", cell)
    days, hh, mm, ss, frac = m.groups()
    frac = (frac or "").ljust(9, "0")[:9]
    total_sec = int(days) * 86400 + int(hh) * 3600 + int(mm) * 60 + int(ss)
    return total_sec * 10 ** 9 + int(frac)


def sample(rng: random.Random):
    op = rng.choice(["min", "max"])
    axis = rng.choice([0, 1])
    skipna = rng.choice([True, False])
    dtype = rng.choice(["datetime64[ns]", "timedelta64[ns]"])
    nrows = rng.randint(2, 4)
    ncols = rng.randint(1, 3)

    if dtype == "datetime64[ns]":
        pool = [
            "1970-01-01 00:00:01",
            "2024-04-16 09:20:00",
            "2024-04-16 09:20:00.123456789",
            "2025-01-01 00:00:00.000000001",
            "1969-12-31 23:59:59.999999999",
        ]
    else:
        pool = [
            "0 days 00:00:01.000000001",
            "10000 days 06:05:01",
            "10000 days 06:05:01.123456789",
            "-10000 days 06:05:01.123456789",
        ]

    rows = [[rng.choice(pool) for _ in range(ncols)] for _ in range(nrows)]
    mode = rng.choice(["none", "partial", "all_slice", "all_frame"])
    if mode == "partial":
        if axis == 1 and ncols >= 2:
            rows[0][rng.randrange(ncols)] = "NaT"
        elif axis == 0 and nrows >= 2:
            rows[rng.randrange(nrows)][0] = "NaT"
        else:
            rows[0][0] = "NaT"
    elif mode == "all_slice":
        if axis == 1:
            r = rng.randrange(nrows)
            rows[r] = ["NaT"] * ncols
        else:
            c = rng.randrange(ncols)
            for r in range(nrows):
                rows[r][c] = "NaT"
    elif mode == "all_frame":
        rows = [["NaT"] * ncols for _ in range(nrows)]

    return {"op": op, "axis": axis, "skipna": skipna, "dtype": dtype, "rows": rows}


def applies(p):
    rows = p["rows"]
    axis = p["axis"]
    op = p["op"]
    skipna = p["skipna"]
    dtype = p["dtype"]
    slices = rows if axis == 1 else [[r[j] for r in rows] for j in range(len(rows[0]))]
    if not any(all(c == "NaT" for c in sl) for sl in slices):
        return False
    for sl in slices:
        if not skipna and any(c == "NaT" for c in sl):
            continue
        vals = [_to_ns(c, dtype) for c in sl if c != "NaT"]
        if not vals:
            continue
        v = max(vals) if op == "max" else min(vals)
        if int(float(v)) != v:
            return True
    return False


def workaround(p):
    import pandas as pd
    dtype = p["dtype"]
    if dtype.startswith("timedelta64"):
        vals = [[pd.NaT if c == "NaT" else pd.Timedelta(_to_ns(c, dtype), unit="ns") for c in r] for r in p["rows"]]
    else:
        vals = [[pd.NaT if c == "NaT" else pd.Timestamp(_to_ns(c, dtype), unit="ns") for c in r] for r in p["rows"]]
    df = pd.DataFrame(vals, dtype=dtype)
    axis = p["axis"]
    op = p["op"]
    skipna = p["skipna"]
    inat = pd.NaT.value
    raw = df.astype("int64")
    is_na = raw == inat
    if skipna:
        fill = raw.max().max() if op == "min" else raw.min().min()
        if pd.isna(fill):
            return [None] * (df.shape[0] if axis == 1 else df.shape[1])
        # Replace NaT with opposite extreme for int64 reduction so no float cast happens
        safe_fill = (2**63 - 1) if op == "min" else -(2**63 - 1)
        filled = raw.where(~is_na, safe_fill)
        reduced = getattr(filled, op)(axis=axis)
        all_na = is_na.all(axis=axis)
        return [None if bad else int(v) for v, bad in zip(reduced.tolist(), all_na.tolist())]
    else:
        any_na = is_na.any(axis=axis)
        reduced = getattr(raw, op)(axis=axis)
        return [None if bad else int(v) for v, bad in zip(reduced.tolist(), any_na.tolist())]
