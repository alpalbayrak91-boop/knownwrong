"""Datetime downcasting truncates pre-epoch timestamps toward zero instead of flooring."""
from datetime import datetime, timezone

FACTORS = {("ns", "us"): 1_000, ("ns", "ms"): 1_000_000, ("us", "ms"): 1_000}
EPOCH = datetime(1970, 1, 1)


def _to_epoch_units(ts_list, unit):
    out = []
    for item in ts_list:
        if item is None:
            out.append(None)
        elif isinstance(item, int):
            out.append(item)
        else:
            dt = datetime(*item)
            delta = dt - EPOCH
            us = (delta.days * 86400 + delta.seconds) * 1_000_000 + delta.microseconds
            out.append(us * 1_000 if unit == "ns" else us)
    return out


def cases():
    return [
        ("Series ms from pre-epoch 1us", True,
         {"api": "series", "src": "us", "dst": "ms", "tz": None, "values": [[1969, 1, 1, 0, 0, 0, 1]]}),
        ("DataFrame ms from pre-epoch 999us", True,
         {"api": "dataframe", "src": "us", "dst": "ms", "tz": "UTC", "values": [[1969, 12, 31, 23, 59, 59, 999001]]}),
        ("Series.dt.cast_time_unit ns to us", True,
         {"api": "series_cast_tu", "src": "ns", "dst": "us", "tz": None, "values": [-1, None, 5]}),
        ("Expr.dt.cast_time_unit ns to ms", True,
         {"api": "expr_cast_tu", "src": "ns", "dst": "ms", "tz": "America/New_York", "values": [-1_000_001]}),
        ("Series.dt.cast_time_unit us to ms", True,
         {"api": "series_cast_tu", "src": "us", "dst": "ms", "tz": None, "values": [-1500]}),
        ("Series ms from post-epoch 1us", False,
         {"api": "series", "src": "us", "dst": "ms", "tz": None, "values": [[1970, 1, 1, 0, 0, 0, 1]]}),
        ("DataFrame ms exact multiple of 1000us", False,
         {"api": "dataframe", "src": "us", "dst": "ms", "tz": None, "values": [[1969, 12, 31, 23, 59, 59, 999000]]}),
        ("Series.dt.cast_time_unit ns to us exact", False,
         {"api": "series_cast_tu", "src": "ns", "dst": "us", "tz": None, "values": [-1000, 0, 1000]}),
        ("Series.dt.cast_time_unit ms to us upcast", False,
         {"api": "series_cast_tu", "src": "ms", "dst": "us", "tz": None, "values": [-1]}),
        ("Series.cast us to ms unaffected", False,
         {"api": "series_cast", "src": "us", "dst": "ms", "tz": None, "values": [-1]}),
    ]


def observed(p):
    import polars as pl

    api, src, dst, tz = p["api"], p["src"], p["dst"], p["tz"]
    if api in ("series", "dataframe"):
        dts = [
            None if v is None else (datetime(*v, tzinfo=timezone.utc) if tz else datetime(*v))
            for v in p["values"]
        ]
        dtype = pl.Datetime(dst, tz)
        s = pl.Series(dts, dtype=dtype) if api == "series" else pl.DataFrame({"t": dts}, schema={"t": dtype})["t"]
    else:
        src_dtype = pl.Datetime(src, tz)
        dst_dtype = pl.Datetime(dst, tz)
        s0 = pl.Series("t", p["values"], dtype=src_dtype)
        if api == "series_cast_tu":
            s = s0.dt.cast_time_unit(dst)
        elif api == "expr_cast_tu":
            s = pl.DataFrame({"t": s0}).select(pl.col("t").dt.cast_time_unit(dst))["t"]
        elif api == "series_cast":
            s = s0.cast(dst_dtype)
        else:
            s = pl.DataFrame({"t": s0}).select(pl.col("t").cast(dst_dtype))["t"]
    return [None if v is None else int(v) for v in s.dt.epoch(dst).to_list()]


def expected(p):
    src, dst = p["src"], p["dst"]
    vals = _to_epoch_units(p["values"], src)
    order = {"ms": 0, "us": 1, "ns": 2}
    if order[src] == order[dst]:
        return vals
    if order[src] > order[dst]:
        factor = FACTORS[(src, dst)]
        return [None if v is None else v // factor for v in vals]
    factor = FACTORS[(dst, src)]
    return [None if v is None else v * factor for v in vals]
