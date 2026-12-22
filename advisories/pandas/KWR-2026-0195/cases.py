"""pandas.Timestamp.isoformat(timespec='nanoseconds') inserts a stray '.' when microseconds are zero."""


def cases():
    return [
        ("whole second, ns timespec", True, {"ts": "2023-01-01 00:00:00", "ns": 0, "spec": "nanoseconds"}),
        ("one nanosecond, ns timespec", True, {"ts": "2023-01-01 00:00:00", "ns": 1, "spec": "nanoseconds"}),
        ("999 nanoseconds, ns timespec", True, {"ts": "2023-06-15 12:34:56", "ns": 999, "spec": "nanoseconds"}),
        ("one microsecond, ns timespec", False, {"ts": "2023-01-01 00:00:00", "ns": 1000, "spec": "nanoseconds"}),
        ("nonzero microseconds and nanoseconds", False, {"ts": "2023-06-15 12:34:56.500000", "ns": 7, "spec": "nanoseconds"}),
        ("whole second, microseconds timespec", False, {"ts": "2023-01-01 00:00:00", "ns": 0, "spec": "microseconds"}),
    ]


def observed(p):
    import pandas as pd
    ts = pd.Timestamp(p["ts"]) + pd.Timedelta(nanoseconds=p["ns"])
    return ts.isoformat(timespec=p["spec"])


def expected(p):
    # pandas documents isoformat as "Return the time formatted according to ISO 8601".
    # The requested timespec gives one decimal point followed by 9 digits for
    # nanoseconds or 6 digits for microseconds.
    date_part, time_part = p["ts"].split(" ")
    hh, mm, ss = time_part.split(":")
    second_text, _, fraction = ss.partition(".")
    microsecond = int(fraction.ljust(6, "0")[:6]) if fraction else 0

    second = int(second_text)
    within_second_ns = microsecond * 1000 + p["ns"]
    second += within_second_ns // 1_000_000_000
    fraction_ns = within_second_ns % 1_000_000_000

    base = "%sT%s:%s:%02d" % (date_part, hh, mm, second)
    if p["spec"] == "nanoseconds":
        return base + ".%09d" % fraction_ns
    return base + ".%06d" % (fraction_ns // 1000)
