"""pandas IntervalArray derives its subtype from the left endpoint only, so an
int64-overflowing right endpoint yields interval[int64] with an object right side."""


def cases():
    return [
        ("right overflows int64", True, {"left": 0, "right": 2 ** 64}),
        ("right overflows int64, large left", True, {"left": 2 ** 62, "right": 2 ** 64}),
        ("right overflows int64, negative left", True, {"left": -5, "right": 2 ** 64}),
        ("both endpoints fit in int64", False, {"left": 0, "right": 2 ** 63 - 1}),
        ("both endpoints fit, negative", False, {"left": -(2 ** 63), "right": 0}),
        ("both endpoints fit, small", False, {"left": 1, "right": 10}),
    ]


def observed(p):
    import pandas as pd
    arr = pd.arrays.IntervalArray([pd.Interval(p["left"], p["right"])])
    return {
        "subtype": str(arr.dtype.subtype),
        "left_dtype": str(arr.left.dtype),
        "right_dtype": str(arr.right.dtype),
    }


def expected(p):
    # The IntervalArray contract (documented in the IntervalArray docstring and
    # enforced for the left endpoint) is that the array's subtype describes both
    # endpoints: an endpoint that does not fit in int64 is not an int64 value, so
    # the array must not advertise an int64 subtype.  The fix makes the right
    # endpoint subject to the same check as the left one, so an overflowing
    # endpoint is rejected rather than silently accepted.
    lo, hi = p["left"], p["right"]
    int64_min, int64_max = -(2 ** 63), 2 ** 63 - 1
    if int64_min <= lo <= int64_max and int64_min <= hi <= int64_max:
        return {"subtype": "int64", "left_dtype": "int64", "right_dtype": "int64"}
    # Out of int64 range: the correct behaviour is to refuse the input, so there
    # is no consistent dtype triple to report.
    return {"subtype": "rejected", "left_dtype": "rejected", "right_dtype": "rejected"}


def same(a, b):
    # On the affected release the overflowing cases return an inconsistent triple
    # (subtype int64, right_dtype object) instead of the rejection marker.
    return a == b
