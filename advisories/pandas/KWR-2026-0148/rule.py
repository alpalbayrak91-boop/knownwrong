from datetime import datetime
import random


def sample(rng: random.Random):
    container = rng.choice(["list", "series", "index"])
    fmt = rng.choice(["ISO8601", "ISO8601", "ISO8601", "mixed"])
    offsets = ["-12:00", "-08:00", "-05:00", "+05:30", "+08:00", "Z", "+00:00", "-00:00"]
    n = rng.randint(2, 5)
    values = []
    for _ in range(n):
        kind = rng.choice(["aware", "aware", "naive_t", "naive_nosec", "naive_space", "naive_date", "missing"])
        day = rng.randint(1, 28)
        hour = rng.randint(0, 23)
        minute = rng.choice([0, 15, 30, 45])
        if kind == "aware":
            off = rng.choice(offsets)
            values.append("2023-10-%02dT%02d:%02d:00%s" % (day, hour, minute, off))
        elif kind == "naive_t":
            us = ".250000" if rng.random() < 0.3 else ""
            values.append("2023-10-%02dT%02d:%02d:00%s" % (day, hour, minute, us))
        elif kind == "naive_nosec":
            values.append("2023-10-%02dT%02d:%02d" % (day, hour, minute))
        elif kind == "naive_space":
            values.append("2023-10-%02d %02d:%02d:00" % (day, hour, minute))
        elif kind == "naive_date":
            values.append("2023-10-%02d" % day)
        else:
            values.append(rng.choice([None, "", "NaT"]))
    return {"container": container, "format": fmt, "values": values}


def applies(p):
    if p.get("format", "ISO8601") != "ISO8601":
        return False
    last_nonzero = False
    for s in p["values"]:
        if s is None or s == "" or s == "NaT":
            continue
        has_time = ("T" in s) or (" " in s)
        norm = (s[:-1] + "+00:00") if s.endswith("Z") else s
        dt = datetime.fromisoformat(norm)
        if dt.tzinfo is not None:
            last_nonzero = dt.utcoffset().total_seconds() != 0
        elif has_time:
            if last_nonzero:
                return True
        else:
            last_nonzero = False
    return False


def workaround(p):
    import pandas as pd

    vals = p["values"]
    c = p.get("container", "series")
    arg = pd.Series(vals) if c == "series" else (pd.Index(vals) if c == "index" else vals)
    res = pd.to_datetime(arg, format="mixed", utc=True)
    return [None if pd.isna(ts) else ts.isoformat() for ts in res]
