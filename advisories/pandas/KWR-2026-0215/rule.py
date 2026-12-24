import random


def sample(rng: random.Random):
    container = rng.choice(["Series", "DatetimeIndex", "DataFrame"])
    if container == "DatetimeIndex":
        op = rng.choice(["add", "radd", "sub"])
    else:
        op = rng.choice(["add", "radd", "sub", "m_add", "m_sub"])
    pool = [
        "2000-01-01 00:00:00.012345678",
        "2000-01-31 00:00:00.012345678",
        "2000-02-29 00:00:00.012345678",
        "2020-06-15 12:00:00.500000000",
    ]
    k = rng.randint(0, 3)
    ts = [None if rng.random() < 0.15 else rng.choice(pool) for _ in range(k)]
    kw = {}
    if rng.random() < 0.85:
        kw["milliseconds"] = rng.choice([0, 1, 4, -4, 250, 500, 1000, 1500, 2000])
    if rng.random() < 0.3:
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
    normalize = rng.random() < 0.1
    return {"container": container, "op": op, "ts": ts, "offset": kw, "n": n, "normalize": normalize}


def applies(p):
    if not any(t is not None for t in p["ts"]):
        return False
    kw = p["offset"]
    if "milliseconds" not in kw or "microseconds" in kw:
        return False
    if not set(kw).issubset({"milliseconds", "hours", "minutes", "seconds"}):
        return False
    sign = -1 if p["op"] in ("sub", "m_sub") else 1
    ms = p["n"] * kw["milliseconds"]
    if ms % 1000 == 0:
        return False
    if not p["normalize"]:
        return True
    # With normalize=True, the bug is visible only when flooring the sub-second shift to whole seconds crosses midnight.
    exact_s = sign * p["n"] * (kw.get("hours", 0) * 3600 + kw.get("minutes", 0) * 60 + kw.get("seconds", 0))
    exact_ms = sign * ms
    floored_ms = (exact_ms // 1000) * 1000
    for text in p["ts"]:
        if text is None:
            continue
        hms, frac = text.split(" ")[1].split(".")
        h, m, s = (int(x) for x in hms.split(":"))
        tod_ns = (h * 3600 + m * 60 + s) * 1_000_000_000 + int(frac.ljust(9, "0"))
        if (tod_ns + exact_s * 1_000_000_000 + exact_ms * 1_000_000) // 86_400_000_000_000 != (
            tod_ns + exact_s * 1_000_000_000 + floored_ms * 1_000_000
        ) // 86_400_000_000_000:
            return True
    return False


def workaround(p):
    import pandas as pd

    s = pd.Series(p["ts"], dtype="datetime64[ns]")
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
    return [None if pd.isna(v) else int(v.value) for v in vals]
