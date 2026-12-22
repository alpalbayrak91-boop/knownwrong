"""polars strptime(exact=False, strict=False) returns null for date-only strings parsed to Datetime."""
import datetime


def cases():
    return [
        ("exact=False, strict=False, date-only format, Datetime", True,
         {"values": ["2024-01-01", "2025-06-03"], "fmt": "%Y-%m-%d",
          "exact": False, "strict": False}),
        ("exact=False, strict=False, single date, Datetime", True,
         {"values": ["2023-12-31"], "fmt": "%Y-%m-%d",
          "exact": False, "strict": False}),
        ("exact=False, strict=False, slash format, Datetime", True,
         {"values": ["2024/02/29", "2020/01/15"], "fmt": "%Y/%m/%d",
          "exact": False, "strict": False}),
        ("exact=True, strict=False, date-only format, Datetime", False,
         {"values": ["2024-01-01", "2025-06-03"], "fmt": "%Y-%m-%d",
          "exact": True, "strict": False}),
        ("exact=False, strict=False, format includes time", False,
         {"values": ["2024-01-01 00:00:00", "2025-06-03 12:30:00"],
          "fmt": "%Y-%m-%d %H:%M:%S", "exact": False, "strict": False}),
        ("exact=False, strict=False, date-only format, Date dtype", False,
         {"values": ["2024-01-01", "2025-06-03"], "fmt": "%Y-%m-%d",
          "exact": False, "strict": False, "dtype": "Date"}),
    ]


def observed(p):
    import polars as pl
    dtype = pl.Date if p.get("dtype") == "Date" else pl.Datetime(time_unit="ns")
    df = pl.DataFrame({"s": p["values"]})
    out = df.with_columns(
        pl.col("s").str.strptime(dtype, p["fmt"], exact=p["exact"], strict=p["strict"])
    )["s"]
    return [None if v is None else v.isoformat() for v in out.to_list()]


def expected(p):
    # The parser's fallback is to parse "a date + zero time component", so a valid
    # date-only string becomes midnight for Datetime, or the date itself for Date.
    # The standard library performs the same explicit-format parsing and supplies
    # zero for the unspecified time components.
    out = []
    for s in p["values"]:
        dt = datetime.datetime.strptime(s, p["fmt"])
        if p.get("dtype") == "Date":
            out.append(dt.date().isoformat())
        else:
            out.append(dt.isoformat())
    return out
