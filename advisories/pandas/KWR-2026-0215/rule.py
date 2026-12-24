import random


def sample(rng: random.Random):
    container = rng.choice(["Series", "DatetimeIndex", "DataFrame"])
    if container == "DatetimeIndex":
        op = rng.choice(["add", "radd", "sub"])
    else:
        op = rng.choice(["add", "radd", "sub", "m_add", "m_sub"])
    unit = rng.choice(["ns", "ns", "us", "ms", "s"])
    if unit == "s":
        pool = [
            "2000-01-01 00:00:00.000000000",
            "2020-06-15 12:00:00.000000000",
            "2020-01-01 23:59:59.000000000",
        ]
    elif unit == "ms":
        pool = [
            "2000-01-01 00:00:00.012000000",
            "2020-06-15 12:00:00.500000000",
            "2020-01-01 23:59:59.998000000",
        ]
    elif unit == "us":
        pool = [
            "2000-01-01 00:00:00.012345000",
            "2020-06-15 12:00:00.500000000",
            "2020-01-01 23:59:59.998000000",
        ]
    else:
        pool = [
            "2000-01-01 00:00:00.012345678",
            "2000-01-31 00:00:00.012345678",
            "2020-06-15 12:00:00.500000000",
            "2020-01-01 23:59:59.998000000",
        ]
    k = rng.randint(0, 3)
    ts = [None if rng.random() < 0.15 else rng.choice(pool) for _ in range(k)]
    kw = {}
    if rng.random() < 0.85:
        kw["milliseconds"] = rng.choice([0, 1, 4, -4, 250, 500, 1000, 1500, 2000])
    if rng.random() < 0.25:
        kw["days"] = rng.choice([1, 2])
    if rng.random() < 0.25:
        kw["seconds"] = rng.choice([1, 3])
    if rng.random() < 0.25:
        kw["minutes"] = rng.choice([1, 2])
    if rng.random() < 0.25:
        kw["hours"] = rng.choice([1, 2])
    if rng.random() < 0.2:
        kw["microseconds"] = rng.choice([500, 4000])
    if not kw:
        kw["seconds"] = 3
    n = rng.choice([0, 1, 1, 2, -1, 3])
    normalize = rng.random() < 0.15
    return {"container": container, "op": op, "unit": unit, "ts": ts, "offset": kw, "n": n, "normalize": normalize}


def applies(p):
    if not any(t is not None for t in p["ts"]):
        return False
    kw = p["offset"]
    unit = p.get("unit", "ns")
    sign = -1 if p["op"] in ("sub", "m_sub") else 1
    n = p["n"]
    ms = n * kw.get("milliseconds", 0)
    us = n * kw.get("microseconds", 0)
    subsec_ns = sign * (ms * 1_000_000 + us * 1_000)

    # Determine the effective truncation unit in ns (None if no truncation).
    trunc_ns = None
    if (
        "milliseconds" in kw
        and "microseconds" not in kw
        and set(kw).issubset({"milliseconds", "hours", "minutes", "seconds"})
        and ms % 1000 != 0
    ):
        trunc_ns = 1_000_000_000
    elif "days" in kw and unit == "s" and (subsec_ns % 1_000_000_000) != 0:
        trunc_ns = 1_000_000_000
    elif "days" in kw and unit == "ms" and (subsec_ns % 1_000_000) != 0:
        trunc_ns = 1_000_000

    if trunc_ns is None:
        return False
    if not p["normalize"]:
        return True

    exact_s = sign * n * (
        kw.get("days", 0) * 86400
        + kw.get("hours", 0) * 3600
        + kw.get("minutes", 0) * 60
        + kw.get("seconds", 0)
    )
    floored_sub_ns = (subsec_ns // trunc_ns) * trunc_ns
    for text in p["ts"]:
        if text is None:
            continue
        hms, frac = text.split(" ")[1].split(".")
        h, m, s = (int(x) for x in hms.split(":"))
        tod_ns = (h * 3600 + m * 60 + s) * 1_000_000_000 + int(frac.ljust(9, "0"))
        if (tod_ns + exact_s * 1_000_000_000 + subsec_ns) // 86_400_000_000_000 != (
            tod_ns + exact_s * 1_000_000_000 + floored_sub_ns
        ) // 86_400_000_000_000:
            return True
    return False


def workaround(p):
    import pandas as pd

    unit = p.get("unit", "ns")
    s = pd.Series(p["ts"], dtype="datetime64[ns]")
    if unit != "ns":
        s = s.astype(f"datetime64[{unit}]")
    if p["container"] == "DatetimeIndex":
        obj = pd.DatetimeIndex(s)
    elif p["container"] == "DataFrame":
        obj = pd.DataFrame({"t": s})
    else:
        obj = s
    kw = p["offset"]
    td = pd.Timedelta(
        days=kw.get("days", 0),
        hours=kw.get("hours", 0),
        minutes=kw.get("minutes", 0),
        seconds=kw.get("seconds", 0),
        milliseconds=kw.get("milliseconds", 0),
        microseconds=kw.get("microseconds", 0),
    ) * p["n"]
    if p["op"] in ("add", "radd", "m_add"):
        res = obj + td
    else:
        res = obj - td
    vals = res["t"] if p["container"] == "DataFrame" else res
    if p["normalize"]:
        vals = vals.normalize() if p["container"] == "DatetimeIndex" else vals.dt.normalize()
    out = []
    for v in vals:
        if pd.isna(v):
            out.append(None)
        else:
            ts = pd.Timestamp(v)
            out.append(int(ts.as_unit("ns").value) if hasattr(ts, "as_unit") else int(ts.value))
    return out
