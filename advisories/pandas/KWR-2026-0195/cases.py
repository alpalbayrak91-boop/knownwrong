"""pandas.Timestamp.isoformat(timespec='nanoseconds') inserts a stray '.000000' when microsecond is zero."""


def cases():
    return [
        ("whole second, ns timespec", True, {"ts": "2023-01-01 00:00:00", "ns": 0, "spec": "nanoseconds", "sep": "T", "tz": None, "unit": "ns"}),
        ("one nanosecond, ns timespec", True, {"ts": "2023-01-01 00:00:00", "ns": 1, "spec": "nanoseconds", "sep": "T", "tz": None, "unit": "ns"}),
        ("999 nanoseconds, sep=' '", True, {"ts": "2023-06-15 12:34:56", "ns": 999, "spec": "nanoseconds", "sep": " ", "tz": None, "unit": "ns"}),
        ("pre-1970 whole second, ns timespec", True, {"ts": "1969-12-31 23:59:59", "ns": 0, "spec": "nanoseconds", "sep": "T", "tz": None, "unit": "ns"}),
        ("UTC tz-aware whole second, ns timespec", True, {"ts": "2023-01-01 00:00:00", "ns": 0, "spec": "nanoseconds", "sep": "T", "tz": "UTC", "unit": "ns"}),
        ("unit='s' whole second, ns timespec", True, {"ts": "2023-01-01 00:00:00", "ns": 0, "spec": "nanoseconds", "sep": "T", "tz": None, "unit": "s"}),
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


def expected(p):
    # Format according to ISO 8601 with the requested separator, timespec, and optional UTC offset.
    date_part, time_part = p["ts"].split(" ")
    hh, mm, ss = time_part.split(":")
    second_text, _, fraction = ss.partition(".")
    microsecond = int(fraction.ljust(6, "0")[:6]) if fraction else 0

    second = int(second_text)
    within_second_ns = microsecond * 1000 + p["ns"]
    second += within_second_ns // 1_000_000_000
    fraction_ns = within_second_ns % 1_000_000_000

    sep = p.get("sep", "T")
    tz = p.get("tz")
    suffix = "+00:00" if tz == "UTC" else ""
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
