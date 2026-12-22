"""pandas.to_datetime(format="ISO8601", utc=True) leaks the previous element's offset onto naive timestamps."""
from datetime import datetime, timezone


def cases():
    return [
        ("naive after -12:00", True,
         {"values": ["2023-10-15T10:30:00-12:00", "2023-10-15T14:30:00"]}),
        ("naive after +05:30", True,
         {"values": ["2023-10-15T10:30:00+05:30", "2023-10-15T14:30:00"]}),
        ("two naive after -08:00", True,
         {"values": ["2023-10-15T10:30:00-08:00", "2023-10-15T14:30:00", "2023-10-15T16:00:00"]}),
        ("naive after Z (zero offset)", False,
         {"values": ["2023-10-15T10:30:00Z", "2023-10-15T14:30:00"]}),
        ("naive after +00:00 (zero offset)", False,
         {"values": ["2023-10-15T10:30:00+00:00", "2023-10-15T14:30:00"]}),
        ("all naive", False,
         {"values": ["2023-10-15T14:30:00", "2023-10-15T16:00:00"]}),
        ("all aware", False,
         {"values": ["2023-10-15T10:30:00-12:00", "2023-10-15T14:30:00+05:30"]}),
        ("naive first, aware second", False,
         {"values": ["2023-10-15T14:30:00", "2023-10-15T10:30:00-12:00"]}),
    ]


def expected(p):
    # Documented rule: with utc=True, timestamps without an offset are localized to UTC
    # (they are not shifted by any neighbouring element's offset). Each element is
    # therefore converted independently: aware -> its own offset, naive -> UTC.
    out = []
    for s in p["values"]:
        dt = datetime.fromisoformat(s)
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        out.append(dt.astimezone(timezone.utc).isoformat())
    return out


def observed(p):
    import pandas as pd
    res = pd.to_datetime(pd.Series(p["values"]), format="ISO8601", utc=True)
    return [ts.isoformat() for ts in res]
