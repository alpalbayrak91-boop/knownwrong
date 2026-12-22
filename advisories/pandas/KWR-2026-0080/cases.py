"""pandas.Series.to_json(date_format='iso') marks tz-naive datetimes as UTC with a trailing 'Z'."""
import json


def cases():
    return [
        ("naive hourly index, iso", True,
         {"index": ["2020-12-28T00:00:00", "2020-12-28T01:00:00", "2020-12-28T02:00:00"],
          "values": [0, 1, 2], "tz": None, "date_format": "iso"}),
        ("naive single timestamp, iso", True,
         {"index": ["2021-06-15T12:30:00"], "values": [7], "tz": None, "date_format": "iso"}),
        ("naive index with sub-second, iso", True,
         {"index": ["2021-01-01T00:00:00.500", "2021-01-01T00:00:01.250"],
          "values": [1, 2], "tz": None, "date_format": "iso"}),
        ("UTC-aware index, iso (Z is correct)", False,
         {"index": ["2020-12-28T00:00:00", "2020-12-28T01:00:00"],
          "values": [0, 1], "tz": "UTC", "date_format": "iso"}),
        ("naive index, epoch format", False,
         {"index": ["2020-12-28T00:00:00", "2020-12-28T01:00:00"],
          "values": [0, 1], "tz": None, "date_format": "epoch"}),
        ("naive index, iso but integer index", False,
         {"index": [10, 20], "values": [0, 1], "tz": None, "date_format": "iso"}),
    ]


def observed(p):
    import pandas as pd
    if isinstance(p["index"][0], str):
        idx = pd.to_datetime(p["index"])
        if p["tz"] is not None:
            idx = idx.tz_localize(p["tz"])
    else:
        idx = pd.Index(p["index"])
    s = pd.Series(p["values"], index=idx)
    return s.to_json(date_format=p["date_format"])


def expected(p):
    # Documented rule (pandas docs, Series.to_json): with date_format='iso' timestamps are
    # written as ISO 8601 strings; a trailing 'Z' denotes UTC. A tz-naive timestamp has no
    # UTC offset, so it must be written without 'Z'. With date_format='epoch' the index is
    # written as integer epoch milliseconds (naive timestamps are taken as UTC epoch values).
    if not isinstance(p["index"][0], str):
        # non-datetime index: keys are plain integers
        return json.dumps({str(k): v for k, v in zip(p["index"], p["values"])},
                          separators=(",", ":"))
    if p["date_format"] == "epoch":
        def to_epoch_ms(ts):
            date, time = ts.split("T")
            y, mo, d = (int(x) for x in date.split("-"))
            hh, mm, ss = time.split(":")
            sec = float(ss)
            days = _days_from_civil(y, mo, d)
            return int(round((days * 86400 + int(hh) * 3600 + int(mm) * 60 + sec) * 1000))
        return json.dumps({str(to_epoch_ms(t)): v for t, v in zip(p["index"], p["values"])},
                          separators=(",", ":"))
    suffix = "Z" if p["tz"] is not None else ""
    out = {}
    for t, v in zip(p["index"], p["values"]):
        date, time = t.split("T")
        if "." in time:
            hms, frac = time.split(".")
            frac = (frac + "000")[:3]
        else:
            hms, frac = time, "000"
        out["%sT%s.%s%s" % (date, hms, frac, suffix)] = v
    return json.dumps(out, separators=(",", ":"))


def _days_from_civil(y, m, d):
    # Howard Hinnant's days_from_civil: days since 1970-01-01
    y -= m <= 2
    era = (y if y >= 0 else y - 399) // 400
    yoe = y - era * 400
    doy = (153 * (m + (-3 if m > 2 else 9)) + 2) // 5 + d - 1
    doe = yoe * 365 + yoe // 4 - yoe // 100 + doy
    return era * 146097 + doe - 719468
