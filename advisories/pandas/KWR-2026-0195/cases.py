"""pandas.Timestamp.isoformat(timespec='nanoseconds') inserts a stray '.000000' when microsecond is zero."""
import datetime
from zoneinfo import ZoneInfo


def cases():
    return [
        ("whole second, ns timespec", True, {"ts": "2023-01-01 00:00:00", "ns": 0, "spec": "nanoseconds", "sep": "T", "tz": None, "unit": "ns"}),
        ("one nanosecond, ns timespec", True, {"ts": "2023-01-01 00:00:00", "ns": 1, "spec": "nanoseconds", "sep": "T", "tz": None, "unit": "ns"}),
        ("999 nanoseconds, sep=' '", True, {"ts": "2023-06-15 12:34:56", "ns": 999, "spec": "nanoseconds", "sep": " ", "tz": None, "unit": "ns"}),
        ("pre-1970 whole second, ns timespec", True, {"ts": "1969-12-31 23:59:59", "ns": 0, "spec": "nanoseconds", "sep": "T", "tz": None, "unit": "ns"}),
        ("UTC tz-aware whole second, ns timespec", True, {"ts": "2023-01-01 00:00:00", "ns": 0, "spec": "nanoseconds", "sep": "T", "tz": "UTC", "unit": "ns"}),
        ("unit='s' whole second, ns timespec", True, {"ts": "2023-01-01 00:00:00", "ns": 0, "spec": "nanoseconds", "sep": "T", "tz": None, "unit": "s"}),
        ("America/New_York tz-aware whole second, ns timespec", True, {"ts": "2023-06-15 12:34:56", "ns": 0, "spec": "nanoseconds", "sep": "T", "tz": "America/New_York", "unit": "ns"}),
        ("unit='s' truncating microseconds to zero, ns timespec", True, {"ts": "2023-06-15 12:34:56.000001", "ns": 0, "spec": "nanoseconds", "sep": "T", "tz": "UTC", "unit": "s"}),
        # Near misses
        ("one microsecond, ns timespec", False, {"ts": "2023-01-01 00:00:00", "ns": 1000, "spec": "nanoseconds", "sep": "T", "tz": None, "unit": "ns"}),
        ("nonzero microseconds and nanoseconds", False, {"ts": "2023-06-15 12:34:56.500000", "ns": 7, "spec": "nanoseconds", "sep": "T", "tz": None, "unit": "ns"}),
        ("whole second, auto timespec", False, {"ts": "2023-01-01 00:00:00", "ns": 0, "spec": "auto", "sep": "T", "tz": None, "unit": "ns"}),
        ("one nanosecond, auto timespec", False, {"ts": "2023-01-01 00:00:00", "ns": 1, "spec": "auto", "sep": "T", "tz": None, "unit": "ns"}),
        ("whole second, microseconds timespec", False, {"ts": "2023-01-01 00:00:00", "ns": 0, "spec": "microseconds", "sep": "T", "tz": None, "unit": "ns"}),
        ("whole second, milliseconds timespec", False, {"ts": "2023-01-01 00:00:00", "ns": 0, "spec": "milliseconds", "sep": "T", "tz": None, "unit": "ns"}),
    ]


def observed(p):
    import pandas as pd

    ts = pd.Timestamp(p["ts"], tz=p.get("tz"))
    unit = p.get("unit", "ns")
    if p["ns"]:
        ts = ts + pd.Timedelta(nanoseconds=p["ns"])
    elif unit != "ns":
        ts = ts.as_unit(unit)
    return ts.isoformat(sep=p.get("sep", "T"), timespec=p["spec"])


def _effective_parts(p):
    date_part, time_part = p["ts"].split(" ")
    hh, mm, ss = time_part.split(":")
    second_text, _, fraction = ss.partition(".")
    microsecond = int(fraction.ljust(6, "0")[:6]) if fraction else 0
    second = int(second_text)
    unit = p.get("unit", "ns")
    if p["ns"]:
        within_second_ns = microsecond * 1000 + p["ns"]
    else:
        if unit == "s":
            microsecond = 0
        elif unit == "ms":
            microsecond = (microsecond // 1000) * 1000
        within_second_ns = microsecond * 1000
    second += within_second_ns // 1_000_000_000
    fraction_ns = within_second_ns % 1_000_000_000
    return date_part, hh, mm, second, fraction_ns


def expected(p):
    date_part, hh, mm, second, fraction_ns = _effective_parts(p)
    sep = p.get("sep", "T")
    tz = p.get("tz")
    if tz is None:
        suffix = ""
    elif tz == "UTC":
        suffix = "+00:00"
    else:
        dt = datetime.datetime.fromisoformat(f"{date_part}T{hh}:{mm}:{second:02d}").replace(tzinfo=ZoneInfo(tz))
        off = dt.utcoffset()
        total_min = int(off.total_seconds() // 60)
        sign = "+" if total_min >= 0 else "-"
        total_min = abs(total_min)
        suffix = f"{sign}{total_min // 60:02d}:{total_min % 60:02d}"
    base = "%s%s%s:%s:%02d" % (date_part, sep, hh, mm, second)
    spec = p["spec"]
    if spec == "nanoseconds":
        return base + ".%09d" % fraction_ns + suffix
    if spec == "microseconds":
        return base + ".%06d" % (fraction_ns // 1000) + suffix
    if spec == "milliseconds":
        return base + ".%03d" % (fraction_ns // 1_000_000) + suffix
    if spec == "seconds":
        return base + suffix
    if spec == "auto":
        if fraction_ns % 1000:
            return base + ".%09d" % fraction_ns + suffix
        if fraction_ns:
            return base + ".%06d" % (fraction_ns // 1000) + suffix
        return base + suffix
    if spec == "minutes":
        return "%s%s%s:%s%s" % (date_part, sep, hh, mm, suffix)
    return "%s%s%s%s" % (date_part, sep, hh, suffix)
