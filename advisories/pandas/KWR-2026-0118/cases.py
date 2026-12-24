"""Timedelta/TimedeltaIndex/Series/DataFrame * / // by a whole-numbered float runs in float64, losing int64 precision."""


def cases():
    v = 2 ** 53 + 1
    return [
        ("Timedelta mul 1.0 on 2**53+1", True, {"container": "Timedelta", "value": v, "op": "mul", "other": 1.0}),
        ("Timedelta rmul 1.0 on 2**53+1", True, {"container": "Timedelta", "value": v, "op": "rmul", "other": 1.0}),
        ("Timedelta truediv 1.0 on 2**53+1", True, {"container": "Timedelta", "value": v, "op": "truediv", "other": 1.0}),
        ("Timedelta floordiv 1.0 on 2**53+1", True, {"container": "Timedelta", "value": v, "op": "floordiv", "other": 1.0}),
        ("Timedelta mul -1.0 on 2**53+1", True, {"container": "Timedelta", "value": v, "op": "mul", "other": -1.0}),
        ("Timedelta mul 2.0 on 2**53+1", True, {"container": "Timedelta", "value": v, "op": "mul", "other": 2.0}),
        ("TimedeltaIndex mul 1.0 on 2**53+1", True, {"container": "TimedeltaIndex", "value": v, "op": "mul", "other": 1.0}),
        ("Series truediv 1.0 on 2**53+1", True, {"container": "Series", "value": v, "op": "truediv", "other": 1.0}),
        ("DataFrame floordiv 1.0 on 2**53+1", True, {"container": "DataFrame", "value": v, "op": "floordiv", "other": 1.0}),
        ("Timedelta mul 1.0 on 2**53+1 us", True, {"container": "Timedelta", "value": v, "unit": "us", "op": "mul", "other": 1.0}),
        # Near misses
        ("Timedelta mul 1 (int) on 2**53+1", False, {"container": "Timedelta", "value": v, "op": "mul", "other": 1}),
        ("Timedelta truediv 2 (int) on 2**53+1", False, {"container": "Timedelta", "value": v, "op": "truediv", "other": 2}),
        ("Timedelta mul 1.5 (non-integral) on 8", False, {"container": "Timedelta", "value": 8, "op": "mul", "other": 1.5}),
        ("Timedelta truediv 2.0 on small value", False, {"container": "Timedelta", "value": 10, "op": "truediv", "other": 2.0}),
        ("Timedelta mul 2.0 on 2**53 (exact in float64)", False, {"container": "Timedelta", "value": 2 ** 53, "op": "mul", "other": 2.0}),
        ("Timedelta mul 0.0 on 2**53+1", False, {"container": "Timedelta", "value": v, "op": "mul", "other": 0.0}),
    ]


def observed(p):
    import pandas as pd

    unit = p.get("unit", "ns")
    td = pd.Timedelta(p["value"], unit)
    container = p.get("container", "Timedelta")
    if container == "TimedeltaIndex":
        obj = pd.TimedeltaIndex([td])
    elif container == "Series":
        obj = pd.Series([td])
    elif container == "DataFrame":
        obj = pd.DataFrame({"a": [td]})
    else:
        obj = td

    other = p["other"]
    op = p["op"]
    if op == "mul":
        res = obj * other
    elif op == "rmul":
        res = other * obj
    elif op == "truediv":
        res = obj / other
    else:
        res = obj // other

    if container == "TimedeltaIndex":
        res = res[0]
    elif container == "Series":
        res = res.iloc[0]
    elif container == "DataFrame":
        res = res["a"].iloc[0]
    return int(res.value)


def expected(p):
    # A Timedelta stores an exact integer tick count; a whole-numbered float has an
    # exact integer equivalent, so binary64 rounding must not change the result.
    unit = p.get("unit", "ns")
    scale = {"ns": 1, "us": 1000, "ms": 1_000_000, "s": 1_000_000_000}[unit]
    v = p["value"]
    other = p["other"]
    if isinstance(other, float) and other.is_integer():
        other = int(other)
    if p["op"] in ("mul", "rmul"):
        ticks = v * other
    elif p["op"] == "truediv":
        # Integer division truncates toward zero.
        q = abs(v) // abs(other)
        ticks = q if (v >= 0) == (other > 0) else -q
    elif p.get("container", "Timedelta") != "Timedelta":
        # TimedeltaIndex/Series/DataFrame floordiv truncates toward zero in pandas.
        q = abs(v) // abs(other)
        ticks = q if (v >= 0) == (other > 0) else -q
    else:
        ticks = v // other
    return int(ticks * scale)
