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
    if rng.random() < 0.1:
        ts = "1970-01-01T00:00:00"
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


def applies(p):
    if p["date_format"] != "epoch" or p["unit"] == "ns":
        return False
    if p["tz"] is not None and not (p["obj"] == "series" and p["where"] == "col"):
        return False
    if p["ts"] in ("NaT", "1970-01-01T00:00:00"):
        return False
    if p["where"] == "index" and p["orient"] in ("records", "values"):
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
