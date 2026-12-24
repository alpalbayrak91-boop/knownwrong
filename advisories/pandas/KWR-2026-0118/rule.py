import math
import random

I8_MIN = -(2 ** 63) + 1
I8_MAX = 2 ** 63 - 1


def sample(rng: random.Random):
    container = rng.choice(["Timedelta", "TimedeltaIndex", "Series", "DataFrame"])
    op = rng.choice(["mul", "rmul", "truediv", "floordiv"])
    unit = rng.choice(["ns", "ns", "ns", "us"])
    if rng.random() < 0.7:
        base = rng.choice([2 ** 53, 2 ** 54, 2 ** 55, 2 ** 56, 2 ** 58])
        delta = rng.choice([1, 2, 3, 5, 7, 9, -1, -3])
        value = base + delta
    else:
        value = rng.randint(1, 1000)
    if rng.random() < 0.4:
        value = -value
    other = rng.choice([1.0, 2.0, 3.0, -1.0, -2.0, 0.0, 1.5, 1, 2, -1])
    if unit == "us":
        # Keep nanosecond conversion inside int64 bounds even when multiplied by 2.
        value = rng.choice([2 ** 53 + 1, 2 ** 53 + 3, -(2 ** 53 + 1), 2 ** 53, 100])
        if other not in (1.0, -1.0, 1, -1, 0.0):
            other = 1.0
    if op == "truediv" and other == 0.0:
        other = 1.0
    if op == "floordiv" and other == 0.0:
        other = 1.0
    if op == "truediv" and container == "Timedelta" and isinstance(other, int):
        # Timedelta / int also rounded through float64 on 3.0.6 (sibling GH#66551 fix).
        op = "floordiv"
    if abs(value * other) > 2 ** 62 and op in ("mul", "rmul"):
        other = rng.choice([1.0, -1.0, 1, -1])
    if unit == "us" and abs(value * 1000) > I8_MAX:
        unit = "ns"
    if op == "mul" and other == 1.5 and value % 2 != 0:
        value += 1
    if op in ("truediv", "floordiv") and other == 1.5:
        other = 2.0
    if op == "rmul" and other == 1.5:
        value = rng.choice([2, 4, 8, 10, 100])
    # Avoid cases where float(value) / 2.0 rounds onto a different integer for non-integral floats
    if isinstance(other, float) and not other.is_integer() and abs(value) > 2 ** 52:
        value = rng.choice([2, 4, 8, 10, 100])
    return {"container": container, "value": value, "unit": unit, "op": op, "other": other}


def applies(p):
    other = p["other"]
    if not isinstance(other, float) or other == 0.0 or not math.isfinite(other) or not other.is_integer():
        return False
    v = p["value"]
    oi = int(other)
    op = p["op"]
    container = p.get("container", "Timedelta")
    if op in ("mul", "rmul"):
        exact = v * oi
        flt = float(v) * other
        if not math.isfinite(flt):
            return False
        fval = int(flt)
    elif op == "truediv" or container != "Timedelta":
        q = abs(v) // abs(oi)
        exact = q if (v >= 0) == (oi > 0) else -q
        flt = float(v) / other
        if not math.isfinite(flt):
            return False
        fval = int(flt)
    else:
        exact = v // oi
        flt = float(v) / other
        if not math.isfinite(flt):
            return False
        fval = math.floor(flt)
    return I8_MIN <= exact <= I8_MAX and I8_MIN <= fval <= I8_MAX and exact != fval


def workaround(p):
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
    if isinstance(other, float) and other.is_integer():
        other = int(other)
    op = p["op"]
    if op == "mul":
        res = obj * other
    elif op == "rmul":
        res = other * obj
    elif op == "truediv":
        if container == "Timedelta":
            # Avoid Timedelta / int float64 rounding on pandas 3.0.6.
            sign = 1 if (p["value"] >= 0) == (other > 0) else -1
            res = sign * (abs(obj) // abs(other))
        else:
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
