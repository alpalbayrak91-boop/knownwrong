"""pandas Series/DataFrame.to_json(date_format='iso' or orient='table') marks tz-naive datetimes as UTC with 'Z'."""
import json


def cases():
    return [
        ("Series DatetimeIndex naive, iso", True,
         {"api": "series_index", "timestamps": ["2020-12-28T00:00:00", "2020-12-28T01:00:00"],
          "values": [0, 1], "tz": None, "date_format": "iso"}),
        ("Series datetime64 values naive, iso", True,
         {"api": "series_values", "timestamps": ["2021-06-15T12:30:00", None],
          "values": [0, 1], "tz": None, "date_format": "iso"}),
        ("DataFrame DatetimeIndex naive, iso", True,
         {"api": "df_index", "timestamps": ["2021-01-01T00:00:00.500", "2021-01-01T00:00:01.250"],
          "values": [1, 2], "tz": None, "date_format": "iso"}),
        ("DataFrame orient=table default date_format", True,
         {"api": "df_table", "timestamps": ["2020-12-28T00:00:00", "2020-12-28T01:00:00"],
          "values": [10, 20], "tz": None, "date_format": "iso"}),
        ("DataFrame datetime64 column naive, iso records", True,
         {"api": "df_column", "timestamps": ["2020-12-28T00:00:00", "2020-12-28T01:00:00"],
          "values": [10, 20], "tz": None, "date_format": "iso"}),
        ("UTC-aware DatetimeIndex, iso (Z is correct)", False,
         {"api": "series_index", "timestamps": ["2020-12-28T00:00:00", "2020-12-28T01:00:00"],
          "values": [0, 1], "tz": "UTC", "date_format": "iso"}),
        ("UTC-aware DataFrame column, iso (Z is correct)", False,
         {"api": "df_column", "timestamps": ["2020-12-28T00:00:00", "2020-12-28T01:00:00"],
          "values": [0, 1], "tz": "UTC", "date_format": "iso"}),
        ("naive DatetimeIndex, epoch format", False,
         {"api": "series_index", "timestamps": ["2020-12-28T00:00:00", "2020-12-28T01:00:00"],
          "values": [0, 1], "tz": None, "date_format": "epoch"}),
        ("all-NaT Series values, iso", False,
         {"api": "series_values", "timestamps": [None, None],
          "values": [0, 1], "tz": None, "date_format": "iso"}),
        ("integer index, iso", False,
         {"api": "int_index", "timestamps": [10, 20],
          "values": [0, 1], "tz": None, "date_format": "iso"}),
    ]


def observed(p):
    import pandas as pd

    api = p["api"]
    if api == "int_index":
        s = pd.Series(p["values"], index=pd.Index(p["timestamps"]))
        return s.to_json(date_format=p["date_format"])

    dt = pd.to_datetime(p["timestamps"])
    if p["tz"] is not None:
        dt = dt.tz_localize(p["tz"])
    if api == "series_index":
        return pd.Series(p["values"], index=dt).to_json(date_format=p["date_format"], orient="index")
    if api == "series_values":
        return pd.Series(dt).to_json(date_format=p["date_format"], orient="values")
    if api == "df_index":
        return pd.DataFrame({"a": p["values"]}, index=dt).to_json(date_format=p["date_format"], orient="index")
    if api == "df_column":
        return pd.DataFrame({"t": dt, "a": p["values"]}).to_json(date_format=p["date_format"], orient="records")
    if api == "df_table":
        # Omit date_format so orient='table' exercises its default ISO formatting.
        raw = pd.DataFrame({"a": p["values"]}, index=dt).to_json(orient="table")
        return json.dumps(json.loads(raw)["data"], separators=(",", ":"))
    raise ValueError(api)


def _fmt_ts(t, tz, date_format):
    if t is None:
        return None
    if date_format == "epoch":
        date, time = t.split("T")
        y, mo, d = (int(x) for x in date.split("-"))
        hh, mm, ss = time.split(":")
        sec = float(ss)
        days = _days_from_civil(y, mo, d)
        return int(round((days * 86400 + int(hh) * 3600 + int(mm) * 60 + sec) * 1000))
    suffix = "Z" if tz is not None else ""
    date, time = t.split("T")
    if "." in time:
        hms, frac = time.split(".")
        frac = (frac + "000")[:3]
    else:
        hms, frac = time, "000"
    return f"{date}T{hms}.{frac}{suffix}"


def _json_key(k):
    return "null" if k is None else str(k)


def expected(p):
    api = p["api"]
    if api == "int_index":
        return json.dumps({str(k): v for k, v in zip(p["timestamps"], p["values"])}, separators=(",", ":"))
    eff_fmt = "iso" if api == "df_table" else p["date_format"]
    fmts = [_fmt_ts(t, p["tz"], eff_fmt) for t in p["timestamps"]]
    if api == "series_index":
        return json.dumps({_json_key(k): v for k, v in zip(fmts, p["values"])}, separators=(",", ":"))
    if api == "series_values":
        return json.dumps(fmts, separators=(",", ":"))
    if api == "df_index":
        return json.dumps({_json_key(k): {"a": v} for k, v in zip(fmts, p["values"])}, separators=(",", ":"))
    if api == "df_column":
        return json.dumps([{"t": t, "a": v} for t, v in zip(fmts, p["values"])], separators=(",", ":"))
    if api == "df_table":
        return json.dumps([{"index": t, "a": v} for t, v in zip(fmts, p["values"])], separators=(",", ":"))
    raise ValueError(api)


def _days_from_civil(y, m, d):
    y -= m <= 2
    era = (y if y >= 0 else y - 399) // 400
    yoe = y - era * 400
    doy = (153 * (m + (-3 if m > 2 else 9)) + 2) // 5 + d - 1
    doe = yoe * 365 + yoe // 4 - yoe // 100 + doy
    return era * 146097 + doe - 719468
