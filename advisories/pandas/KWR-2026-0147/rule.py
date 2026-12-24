import datetime
import random
import re


def _unit(dtype):
    m = re.search(r"\[(ns|us|ms|s)\]$", dtype)
    return m.group(1) if m else "ns"


def _to_int(cell, dtype):
    u = _unit(dtype)
    scale = {"ns": 10 ** 9, "us": 10 ** 6, "ms": 10 ** 3, "s": 1}[u]
    digits = {"ns": 9, "us": 6, "ms": 3, "s": 0}[u]
    if dtype.startswith("datetime64"):
        date_part, _, frac = cell.partition(".")
        t = datetime.datetime.strptime(date_part, "%Y-%m-%d %H:%M:%S")
        seconds = int((t - datetime.datetime(1970, 1, 1)).total_seconds())
        fval = int(frac.ljust(digits, "0")[:digits]) if digits else 0
        return seconds * scale + fval
    if isinstance(cell, int):
        return cell
    m = re.match(r"^(-?\d+) days (\d{2}):(\d{2}):(\d{2})(?:\.(\d+))?$", cell)
    days, hh, mm, ss, frac = m.groups()
    fval = int((frac or "").ljust(digits, "0")[:digits]) if digits else 0
    total_sec = int(days) * 86400 + int(hh) * 3600 + int(mm) * 60 + int(ss)
    return total_sec * scale + fval


def sample(rng: random.Random):
    op = rng.choice(["min", "max"])
    axis = rng.choice([0, 1])
    skipna = rng.choice([True, False])
    dtype = rng.choice(["datetime64[ns]", "timedelta64[ns]", "datetime64[us]", "timedelta64[us]"])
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
    elif dtype == "timedelta64[ns]":
        pool = [
            "0 days 00:00:01.000000001",
            "10000 days 06:05:01",
            "10000 days 06:05:01.123456789",
            "-10000 days 06:05:01.123456789",
        ]
    elif dtype == "datetime64[us]":
        pool = [
            "2024-04-16 09:20:00.123456",
            "2300-01-01 00:00:00",
            "2300-01-01 00:00:00.000001",
            "1600-01-01 00:00:00.000001",
        ]
    else:
        pool = [
            "0 days 00:00:01.000001",
            "10000 days 06:05:01.000001",
            10 ** 16 + 1,
            -(10 ** 16 + 1),
        ]

    rows = [[rng.choice(pool) for _ in range(ncols)] for _ in range(nrows)]
    mode = rng.choice(["none", "partial", "all_slice", "all_slice", "all_frame"])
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
        vals = [_to_int(c, dtype) for c in sl if c != "NaT"]
        if not vals:
            continue
        v = max(vals) if op == "max" else min(vals)
        if int(float(v)) != v:
            return True
    return False


def workaround(p):
    import numpy as np
    import pandas as pd

    dtype = p["dtype"]
    u = _unit(dtype)
    if dtype.startswith("timedelta64"):
        arr = np.array(
            [[np.timedelta64("NaT", u) if c == "NaT" else np.timedelta64(_to_int(c, dtype), u) for c in r] for r in p["rows"]],
            dtype=dtype,
        )
    else:
        arr = np.array(
            [[np.datetime64("NaT", u) if c == "NaT" else np.datetime64(_to_int(c, dtype), u) for c in r] for r in p["rows"]],
            dtype=dtype,
        )
    df = pd.DataFrame(arr)
    axis = p["axis"]
    op = p["op"]
    skipna = p["skipna"]
    inat = np.iinfo(np.int64).min
    raw = df.astype("int64")
    is_na = raw == inat
    if skipna:
        safe_fill = (2 ** 63 - 1) if op == "min" else -(2 ** 63 - 1)
        filled = raw.where(~is_na, safe_fill)
        reduced = getattr(filled, op)(axis=axis)
        all_na = is_na.all(axis=axis)
        return [None if bad else int(v) for v, bad in zip(reduced.tolist(), all_na.tolist())]
    else:
        any_na = is_na.any(axis=axis)
        reduced = getattr(raw, op)(axis=axis)
        return [None if bad else int(v) for v, bad in zip(reduced.tolist(), any_na.tolist())]
