"""pandas.to_datetime(format='ISO8601') leaks a prior nonzero UTC offset onto naive datetimes."""
from datetime import datetime, timezone


def cases():
    return [
        ("naive datetime after -12:00", True, {
            "container": "series", "format": "ISO8601",
            "values": ["2023-10-15T10:30:00-12:00", "2023-10-15T14:30:00"],
        }),
        ("naive datetime after None following +05:30", True, {
            "container": "list", "format": "ISO8601",
            "values": ["2023-10-15T10:30:00+05:30", None, "2023-10-15 14:30:00"],
        }),
        ("two naive datetimes after -08:00", True, {
            "container": "index", "format": "ISO8601",
            "values": ["2023-10-15T10:30:00-08:00", "2023-10-15T14:30:00", "2023-10-15T16:00:00.250000"],
        }),
        ("naive without seconds after 'NaT' following -05:00", True, {
            "container": "list", "format": "ISO8601",
            "values": ["2023-10-15T10:30:00-05:00", "NaT", "2023-10-15T14:30"],
        }),
        ("naive after Z (zero offset resets)", False, {
            "container": "series", "format": "ISO8601",
            "values": ["2023-10-15T10:30:00-05:00", "2023-10-15T10:30:00Z", "2023-10-15T14:30:00"],
        }),
        ("date-only naive after -12:00", False, {
            "container": "list", "format": "ISO8601",
            "values": ["2023-10-15T10:30:00-12:00", "2023-10-15"],
        }),
        ("format='mixed' with naive after -12:00", False, {
            "container": "series", "format": "mixed",
            "values": ["2023-10-15T10:30:00-12:00", "2023-10-15T14:30:00"],
        }),
        ("all naive", False, {
            "container": "list", "format": "ISO8601",
            "values": ["2023-10-15T14:30:00", "2023-10-15T16:00:00"],
        }),
        ("naive first, aware second", False, {
            "container": "series", "format": "ISO8601",
            "values": ["2023-10-15T14:30:00", "2023-10-15T10:30:00-12:00"],
        }),
    ]


def _parse_iso(s):
    if s.endswith("Z"):
        s = s[:-1] + "+00:00"
    dt = datetime.fromisoformat(s)
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc).isoformat()


def expected(p):
    # With utc=True, each element is converted independently: aware uses its own offset,
    # naive is localized to UTC, and None/empty/'NaT' becomes missing.
    out = []
    for s in p["values"]:
        if s is None or s == "" or s == "NaT":
            out.append(None)
        else:
            out.append(_parse_iso(s))
    return out


def observed(p):
    import pandas as pd

    vals = p["values"]
    c = p.get("container", "series")
    arg = pd.Series(vals) if c == "series" else (pd.Index(vals) if c == "index" else vals)
    res = pd.to_datetime(arg, format=p.get("format", "ISO8601"), utc=True)
    return [None if pd.isna(ts) else ts.isoformat() for ts in res]
