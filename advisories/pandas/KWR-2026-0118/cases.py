"""Timedelta * / // by a whole-numbered float is done in float64, losing int64 precision."""


def cases():
    return [
        ("mul 1.0 on 2**53+1", True, {"value": 2 ** 53 + 1, "op": "mul", "other": 1.0}),
        ("floordiv 1.0 on 2**53+1", True, {"value": 2 ** 53 + 1, "op": "floordiv", "other": 1.0}),
        ("mul 2.0 on 2**53+1", True, {"value": 2 ** 53 + 1, "op": "mul", "other": 2.0}),
        ("truediv 1.0 on 2**53+1", True, {"value": 2 ** 53 + 1, "op": "truediv", "other": 1.0}),
        ("mul 1.0 on 2**53+3", True, {"value": 2 ** 53 + 3, "op": "mul", "other": 1.0}),
        # Near misses: an int operand, a non-integral float, or float64 evaluation
        # that produces the same nanosecond count as exact arithmetic.
        ("mul 1 (int) on 2**53+1", False, {"value": 2 ** 53 + 1, "op": "mul", "other": 1}),
        ("truediv 2 (int) on 2**53+1", False, {"value": 2 ** 53 + 1, "op": "truediv", "other": 2}),
        ("mul 1.5 (non-integral) on 8", False, {"value": 8, "op": "mul", "other": 1.5}),
        ("truediv 2.0 on small value", False, {"value": 10, "op": "truediv", "other": 2.0}),
        ("mul 2.0 on 2**53 (result is float64-representable)", False,
         {"value": 2 ** 53, "op": "mul", "other": 2.0}),
    ]


def observed(p):
    import pandas as pd
    td = pd.Timedelta(p["value"], "ns")
    other = p["other"]
    if p["op"] == "mul":
        res = td * other
    elif p["op"] == "truediv":
        res = td / other
    else:
        res = td // other
    return int(res.value)


def expected(p):
    # A Timedelta is an integer nanosecond count, and a whole-numbered float has
    # an exact integer equivalent. Exact integer arithmetic therefore gives the
    # required count; a binary64 round trip must not change it.
    v = p["value"]
    other = p["other"]
    if isinstance(other, float) and other.is_integer():
        other = int(other)
    if p["op"] == "mul":
        return v * other
    if p["op"] == "truediv":
        # Integer nanosecond division truncates toward zero.
        q = abs(v) // abs(other)
        return q if (v >= 0) == (other > 0) else -q
    # Floor division of the exact nanosecond count.
    return v // other
