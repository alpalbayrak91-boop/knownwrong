"""Condition rule for KWR-2026-0155.

Note: workaround() is omitted because the fixed behavior of assert_series_equal /
assert_frame_equal on mismatched inputs is to raise AssertionError, which the rule
checker currently rejects in workaround() (model.py requires outcome == 'right' and
forbids catching exceptions inside workaround()).
"""
import math


def sample(rng):
    inf = float("inf")
    ninf = float("-inf")
    nan = float("nan")
    dtype = rng.choice(["Float64", "Float32"])
    n = rng.randint(1, 4)
    rtol = rng.choice([0.0, 1e-5, 1e-3])
    atol = rng.choice([0.0, 1e-8, 1e-6])
    frame = rng.choice([False, True])

    left = []
    right = []
    mode = rng.choice(["inf_right", "opp_inf", "clean", "clean", "close"])
    for i in range(n):
        if i == 0 and mode == "inf_right":
            left.append(rng.choice([-5.0, 0.0, 1.0, 2.5]))
            right.append(rng.choice([inf, ninf]))
        elif i == 0 and mode == "opp_inf":
            s = rng.choice([inf, ninf])
            left.append(s)
            right.append(-s)
        elif mode == "close" and dtype == "Float64" and (rtol > 0 or atol > 0):
            v = rng.choice([1.0, 2.0, -3.0])
            eps = min(atol, 1e-9) if atol > 0 else rtol * abs(v) * 0.1
            left.append(v)
            right.append(v + eps)
        else:
            v = rng.choice([None, -1.0, 0.0, 1.0, 2.0, inf, ninf, nan])
            left.append(v)
            right.append(v)

    return {
        "left": left,
        "right": right,
        "dtype": dtype,
        "frame": frame,
        "rtol": rtol,
        "atol": atol,
    }


def applies(p):
    rtol = p["rtol"]
    atol = p["atol"]
    has_bad_right_inf = False
    for left, right in zip(p["left"], p["right"]):
        if left is None and right is None:
            continue
        if (left is None) != (right is None):
            return False
        if math.isnan(left) and math.isnan(right):
            continue
        if math.isnan(left) or math.isnan(right):
            return False
        if left == right:
            continue
        if math.isinf(right):
            has_bad_right_inf = True
            continue
        if math.isinf(left):
            return False
        if abs(left - right) > atol + rtol * abs(right):
            return False
    return has_bad_right_inf
