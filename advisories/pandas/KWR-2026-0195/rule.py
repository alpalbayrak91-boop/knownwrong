import random


def sample(rng: random.Random):
    ts = rng.choice([
        "2023-01-01 00:00:00",
        "2023-06-15 12:34:56",
        "1969-12-31 23:59:59",
        "2023-06-15 12:34:56.000001",
        "2023-06-15 12:34:56.500000",
        "2023-06-15 12:34:56.001000",
    ])
    ns = rng.choice([0, 0, 1, 7, 999, 1000, 1001])
    spec = rng.choice(["nanoseconds", "nanoseconds", "nanoseconds", "auto", "microseconds", "milliseconds", "seconds"])
    sep = rng.choice(["T", " ", "_"])
    tz = rng.choice([None, None, "UTC", "America/New_York", "Asia/Tokyo"])
    if ns:
        unit = "ns"
    else:
        unit = rng.choice(["ns", "us", "ms", "s"])
    return {"ts": ts, "ns": ns, "spec": spec, "sep": sep, "tz": tz, "unit": unit}


def applies(p):
    if p["spec"] != "nanoseconds":
        return False
    _, time_part = p["ts"].split(" ")
    _, _, ss = time_part.split(":")
    _, _, fraction = ss.partition(".")
    microsecond = int(fraction.ljust(6, "0")[:6]) if fraction else 0
    unit = p.get("unit", "ns")
    if p["ns"]:
        total_ns = microsecond * 1000 + p["ns"]
    else:
        if unit == "s":
            microsecond = 0
        elif unit == "ms":
            microsecond = (microsecond // 1000) * 1000
        total_ns = microsecond * 1000
    eff_us = (total_ns % 1_000_000_000) // 1000
    return eff_us == 0


def workaround(p):
    import pandas as pd

    ts = pd.Timestamp(p["ts"], tz=p.get("tz"))
    unit = p.get("unit", "ns")
    if p["ns"]:
        ts = ts + pd.Timedelta(nanoseconds=p["ns"])
    elif unit != "ns":
        ts = ts.as_unit(unit)
    spec = p["spec"]
    sep = p.get("sep", "T")
    if spec == "nanoseconds":
        base = ts.isoformat(sep=sep, timespec="microseconds")
        dot = base.rfind(".")
        return base[: dot + 7] + f"{ts.nanosecond:03d}" + base[dot + 7 :]
    return ts.isoformat(sep=sep, timespec=spec)
