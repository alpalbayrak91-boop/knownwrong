"""RelativeDeltaOffset omitted 'milliseconds' from as_unit() handling, flooring sub-second shifts to seconds."""
import datetime


def cases():
    ts = ["2000-01-01 00:00:00.012345678", "2000-01-31 00:00:00.012345678"]
    return [
        ("Series + DateOffset(milliseconds=4)", True, {
            "container": "Series", "op": "add", "ts": ts, "offset": {"milliseconds": 4}, "n": 1, "normalize": False,
        }),
        ("Series - DateOffset(milliseconds=4) floors to -1s", True, {
            "container": "Series", "op": "sub", "ts": ts, "offset": {"milliseconds": 4}, "n": 1, "normalize": False,
        }),
        ("DatetimeIndex + DateOffset(hours=1, milliseconds=1500)", True, {
            "container": "DatetimeIndex", "op": "add", "ts": ts, "offset": {"hours": 1, "milliseconds": 1500}, "n": 1, "normalize": False,
        }),
        ("DataFrame + DateOffset(milliseconds=250, n=3)", True, {
            "container": "DataFrame", "op": "radd", "ts": ts, "offset": {"milliseconds": 250}, "n": 3, "normalize": False,
        }),
        ("Series + DateOffset(milliseconds=1000) exact second", False, {
            "container": "Series", "op": "add", "ts": ts, "offset": {"milliseconds": 1000}, "n": 1, "normalize": False,
        }),
        ("Series + DateOffset(microseconds=4000)", False, {
            "container": "Series", "op": "add", "ts": ts, "offset": {"microseconds": 4000}, "n": 1, "normalize": False,
        }),
        ("Series + DateOffset(milliseconds=4, microseconds=500)", False, {
            "container": "Series", "op": "add", "ts": ts, "offset": {"milliseconds": 4, "microseconds": 500}, "n": 1, "normalize": False,
        }),
        ("Series + DateOffset(milliseconds=4, normalize=True)", False, {
            "container": "Series", "op": "add", "ts": ts, "offset": {"milliseconds": 4}, "n": 1, "normalize": True,
        }),
    ]


def _make_obj(pd, p):
    unit = p.get("unit", "ns")
    s = pd.Series(p["ts"], dtype="datetime64[ns]")
    if unit != "ns":
        s = s.astype(f"datetime64[{unit}]")
    if p["container"] == "Series":
        return s
    if p["container"] == "DatetimeIndex":
        return pd.DatetimeIndex(s)
    if p["container"] == "DataFrame":
        return pd.DataFrame({"t": s})
    raise ValueError(p["container"])


def _to_out(pd, res, container):
    vals = res["t"] if container == "DataFrame" else res
    out = []
    for v in vals:
        if pd.isna(v):
            out.append(None)
        else:
            ts = pd.Timestamp(v)
            out.append(int(ts.as_unit("ns").value) if hasattr(ts, "as_unit") else int(ts.value))
    return out


def observed(p):
    import pandas as pd

    obj = _make_obj(pd, p)
    offset = pd.DateOffset(n=p["n"], normalize=p["normalize"], **p["offset"])
    op = p["op"]
    if op == "add":
        res = obj + offset
    elif op == "radd":
        res = offset + obj
    elif op == "sub":
        res = obj - offset
    elif op == "m_add":
        res = obj.add(offset)
    elif op == "m_sub":
        res = obj.sub(offset)
    else:
        raise ValueError(op)
    return _to_out(pd, res, p["container"])


def expected(p):
    kw = p["offset"]
    sign = -1 if p["op"] in ("sub", "m_sub") else 1
    step_ns = (
        kw.get("days", 0) * 86_400_000_000_000
        + kw.get("hours", 0) * 3_600_000_000_000
        + kw.get("minutes", 0) * 60_000_000_000
        + kw.get("seconds", 0) * 1_000_000_000
        + kw.get("milliseconds", 0) * 1_000_000
        + kw.get("microseconds", 0) * 1_000
    )
    delta_ns = sign * p["n"] * step_ns
    epoch = datetime.datetime(1970, 1, 1)
    out = []
    for text in p["ts"]:
        if text is None:
            out.append(None)
            continue
        whole, fraction = text.split(".")
        dt = datetime.datetime.strptime(whole, "%Y-%m-%d %H:%M:%S")
        elapsed = dt - epoch
        base_ns = (elapsed.days * 86400 + elapsed.seconds) * 1_000_000_000 + int(fraction.ljust(9, "0"))
        shifted_ns = base_ns + delta_ns
        if p["normalize"]:
            out.append((shifted_ns // 86_400_000_000_000) * 86_400_000_000_000)
        else:
            out.append(shifted_ns)
    return out
