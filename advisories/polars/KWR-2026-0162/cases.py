"""polars strptime/to_datetime(exact=False, strict=False) returns null for date-only strings parsed to Datetime."""
import datetime
import re


def cases():
    return [
        ("exact=False, strict=False, date-only format, Datetime ns", True,
         {"values": ["2024-01-01", "2025-06-03"], "fmt": "%Y-%m-%d",
          "exact": False, "strict": False, "dtype": "Datetime_ns"}),
        ("exact=False, strict=False, single date, Datetime us", True,
         {"values": ["2023-12-31"], "fmt": "%Y-%m-%d",
          "exact": False, "strict": False, "dtype": "Datetime_us"}),
        ("exact=False, strict=False, slash format, Datetime ms", True,
         {"values": ["2024/02/29", "2020/01/15"], "fmt": "%Y/%m/%d",
          "exact": False, "strict": False, "dtype": "Datetime_ms"}),
        ("exact=False, strict=False, to_datetime format=None", True,
         {"values": ["2024-01-01", "2025-06-03"], "fmt": None,
          "exact": False, "strict": False, "api": "expr_to_datetime", "dtype": "Datetime_us"}),
        ("exact=False, strict=False, Series.str.to_datetime", True,
         {"values": ["2024-01-01", "2025-06-03"], "fmt": "%Y-%m-%d",
          "exact": False, "strict": False, "api": "series_to_datetime", "dtype": "Datetime_us"}),
        ("exact=False, strict=False, surrounding text", True,
         {"values": ["date: 2024-01-01!", "[2025-06-03]"], "fmt": "%Y-%m-%d",
          "exact": False, "strict": False, "dtype": "Datetime_us"}),
        ("exact=False, strict=False, UTC Datetime target", True,
         {"values": ["2024-01-01", "2025-06-03"], "fmt": "%Y-%m-%d",
          "exact": False, "strict": False, "dtype": "Datetime_us_UTC"}),
        ("exact=True, strict=False, date-only format, Datetime", False,
         {"values": ["2024-01-01", "2025-06-03"], "fmt": "%Y-%m-%d",
          "exact": True, "strict": False, "dtype": "Datetime_ns"}),
        ("exact=False, strict=False, format includes time", False,
         {"values": ["2024-01-01 00:00:00", "2025-06-03 12:30:00"],
          "fmt": "%Y-%m-%d %H:%M:%S", "exact": False, "strict": False, "dtype": "Datetime_ns"}),
        ("exact=False, strict=False, date-only format, Date dtype", False,
         {"values": ["2024-01-01", "2025-06-03"], "fmt": "%Y-%m-%d",
          "exact": False, "strict": False, "dtype": "Date"}),
        ("exact=False, strict=False, timezone offset format with time", False,
         {"values": ["2024-01-01 12:00:00 +00:00"], "fmt": "%Y-%m-%d %H:%M:%S %z",
          "exact": False, "strict": False, "dtype": "Datetime_us"}),
    ]


_FMT_PATTERNS = {
    "%Y-%m-%d": r"\d{4}-\d{2}-\d{2}",
    "%Y/%m/%d": r"\d{4}/\d{2}/\d{2}",
    "%Y%m%d": r"\d{8}",
    "%d-%m-%Y": r"\d{2}-\d{2}-\d{4}",
    "%Y-%m-%d %H:%M:%S": r"\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2}",
    "%Y-%m-%d %H:%M": r"\d{4}-\d{2}-\d{2} \d{2}:\d{2}",
    "%Y-%m-%d %H:%M:%S %z": r"\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2} [+-]\d{2}:\d{2}",
}


def _dtype_obj(pl, name):
    if name == "Date":
        return pl.Date
    if name == "Datetime_ms":
        return pl.Datetime(time_unit="ms")
    if name == "Datetime_us":
        return pl.Datetime(time_unit="us")
    if name == "Datetime_us_UTC":
        return pl.Datetime(time_unit="us", time_zone="UTC")
    return pl.Datetime(time_unit="ns")


def observed(p):
    import polars as pl

    api = p.get("api", "expr_strptime")
    dname = p.get("dtype", "Datetime_ns")
    dtype = _dtype_obj(pl, dname)
    fmt = p["fmt"]
    exact = p["exact"]
    strict = p["strict"]
    if api == "series_strptime":
        out = pl.Series("s", p["values"], dtype=pl.String).str.strptime(dtype, fmt, exact=exact, strict=strict)
    elif api == "series_to_datetime":
        tu = "ms" if dname == "Datetime_ms" else ("us" if dname.startswith("Datetime_us") else "ns")
        tz = "UTC" if dname == "Datetime_us_UTC" else None
        out = pl.Series("s", p["values"], dtype=pl.String).str.to_datetime(
            format=fmt, time_unit=tu, time_zone=tz, exact=exact, strict=strict
        )
    elif api == "expr_to_datetime":
        tu = "ms" if dname == "Datetime_ms" else ("us" if dname.startswith("Datetime_us") else "ns")
        tz = "UTC" if dname == "Datetime_us_UTC" else None
        out = pl.DataFrame({"s": p["values"]}, schema={"s": pl.String}).select(
            pl.col("s").str.to_datetime(format=fmt, time_unit=tu, time_zone=tz, exact=exact, strict=strict)
        )["s"]
    else:
        out = pl.DataFrame({"s": p["values"]}, schema={"s": pl.String}).select(
            pl.col("s").str.strptime(dtype, fmt, exact=exact, strict=strict)
        )["s"]
    return [None if v is None else v.isoformat() for v in out.to_list()]


def _infer_fmt_from_first(values):
    for s in values:
        if s is None:
            continue
        if re.fullmatch(r"\d{4}-\d{2}-\d{2}", s):
            return "%Y-%m-%d"
        if re.fullmatch(r"\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2}", s):
            return "%Y-%m-%d %H:%M:%S"
        if re.fullmatch(r"\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}", s):
            return "%Y-%m-%dT%H:%M:%S"
        return None
    return None


def expected(p):
    # Documented contract: strptime/to_datetime parses the date portion (plus zero
    # time when the format has no time fields) for Datetime, or the Date itself.
    # For timezone-aware Datetime targets with a naive format, Polars attaches UTC.
    fmt = p["fmt"]
    dname = p.get("dtype", "Datetime_ns")
    exact = p["exact"]
    inferred = _infer_fmt_from_first(p["values"]) if fmt is None else fmt
    out = []
    for s in p["values"]:
        if s is None:
            out.append(None)
            continue
        if fmt is None and inferred is None:
            try:
                dt = datetime.datetime.fromisoformat(s)
            except ValueError:
                out.append(None)
                continue
        else:
            use_fmt = inferred
            target = s
            if not exact and use_fmt in _FMT_PATTERNS:
                m = re.search(_FMT_PATTERNS[use_fmt], s)
                if not m:
                    out.append(None)
                    continue
                target = m.group(0)
            try:
                dt = datetime.datetime.strptime(target, use_fmt)
            except ValueError:
                out.append(None)
                continue
        if dname == "Date":
            out.append(dt.date().isoformat())
        elif dname == "Datetime_us_UTC":
            if dt.tzinfo is None:
                dt = dt.replace(tzinfo=datetime.timezone.utc)
            out.append(dt.isoformat())
        else:
            if dt.tzinfo is not None:
                dt = dt.astimezone(datetime.timezone.utc)
            out.append(dt.isoformat())
    return out
