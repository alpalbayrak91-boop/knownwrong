from datetime import datetime
import random


def sample(rng: random.Random):
    obj = rng.choice(["df", "series"])
    where = rng.choice(["index", "col"])
    unit = rng.choice(["s", "ms", "us", "ns"])
    tz = rng.choice([None, None, None, "UTC"])
    date_format = rng.choice(["epoch", "epoch", "epoch", "iso"])
    date_unit = rng.choice(["s", "ms", "us", "ns"])
    if obj == "series":
        orient = rng.choice(["index", "split", "values"])
    else:
        orient = rng.choice(["columns", "index", "split", "records", "values"])
    r = rng.random()
    if r < 0.08:
        ts = "1970-01-01T00:00:00"
    elif r < 0.16:
        if unit == "s":
            ts = rng.choice(["1969-12-31T23:59:59", "1970-01-01T00:00:01"])
        elif unit == "ms":
            ts = rng.choice(["1970-01-01T00:00:00.500", "1969-12-31T23:59:59"])
        else:
            ts = rng.choice(["1970-01-01T00:00:00.000500", "1970-01-01T00:00:00.500", "1969-12-31T23:59:59"])
    else:
        year = rng.randint(2005, 2025)
        month = rng.randint(1, 12)
        day = rng.randint(1, 28)
        hour = rng.randint(0, 23)
        minute = rng.randint(0, 59)
        sec = rng.randint(0, 59)
        if unit == "s":
            ts = f"{year:04d}-{month:02d}-{day:02d}T{hour:02d}:{minute:02d}:{sec:02d}"
        elif unit == "ms":
            ms = rng.randint(0, 999)
            ts = f"{year:04d}-{month:02d}-{day:02d}T{hour:02d}:{minute:02d}:{sec:02d}.{ms:03d}"
        else:
            us = rng.randint(0, 999999)
            ts = f"{year:04d}-{month:02d}-{day:02d}T{hour:02d}:{minute:02d}:{sec:02d}.{us:06d}"
    return {
        "obj": obj,
        "where": where,
        "ts": ts,
        "unit": unit,
        "tz": tz,
        "orient": orient,
        "date_format": date_format,
        "date_unit": date_unit,
    }


def _epoch_value(ts, date_unit):
    if ts == "NaT":
        return None
    dt = datetime.fromisoformat(ts)
    delta = dt - datetime(1970, 1, 1)
    total_us = (delta.days * 86400 + delta.seconds) * 1_000_000 + delta.microseconds
    if date_unit == "s":
        return total_us // 1_000_000
    if date_unit == "ms":
        return total_us // 1_000
    if date_unit == "us":
        return total_us
    return total_us * 1_000


def applies(p):
    if p["date_format"] != "epoch" or p["unit"] == "ns":
        return False
    if p["tz"] is not None and not (p["obj"] == "series" and p["where"] == "col"):
        return False
    if p["where"] == "index" and p["orient"] in ("records", "values"):
        return False
    ev = _epoch_value(p["ts"], p.get("date_unit", "ms"))
    if ev is None or ev == 0:
        return False
    return True


def workaround(p):
    import json
    import pandas as pd

    base = pd.DatetimeIndex([p["ts"]])
    values = base.values.astype("datetime64[%s]" % p["unit"])
    dt = pd.Index(values)
    if p.get("tz") is not None:
        dt = dt.tz_localize(p["tz"]).as_unit("ns")
    else:
        dt = dt.astype("datetime64[ns]")
    orient = p.get("orient", "columns")
    date_format = p.get("date_format", "epoch")
    date_unit = p.get("date_unit", "ms")
    if p.get("obj", "df") == "series":
        obj = pd.Series([12], index=dt) if p.get("where", "index") == "index" else pd.Series(dt)
    else:
        obj = pd.DataFrame({"v": [12]}, index=dt) if p.get("where", "index") == "index" else pd.DataFrame({"t": dt, "v": [12]})
    return json.loads(obj.to_json(orient=orient, date_format=date_format, date_unit=date_unit))
