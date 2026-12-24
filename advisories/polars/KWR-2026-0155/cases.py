"""assert_series_equal and assert_frame_equal must reject finite or opposite-sign values vs infinity."""
import math


def cases():
    return [
        ("Float64 finite left vs +inf right, default tolerance", True,
         {"left": [1.0], "right": [float("inf")], "dtype": "Float64",
          "frame": False, "rtol": 1e-5, "atol": 1e-8}),
        ("Float32 +inf left vs -inf right", True,
         {"left": [float("inf")], "right": [float("-inf")], "dtype": "Float32",
          "frame": False, "rtol": 1e-5, "atol": 1e-8}),
        ("assert_frame_equal close finite + finite vs -inf", True,
         {"left": [1.0, 2.0], "right": [1.0 + 1e-9, float("-inf")], "dtype": "Float64",
          "frame": True, "rtol": 1e-5, "atol": 1e-8}),
        ("Float64 finite vs +inf with rtol=0.0", True,
         {"left": [1.0], "right": [float("inf")], "dtype": "Float64",
          "frame": False, "rtol": 0.0, "atol": 0.0}),
        ("same-sign infinities are equal", False,
         {"left": [float("inf"), float("-inf")], "right": [float("inf"), float("-inf")],
          "dtype": "Float64", "frame": False, "rtol": 1e-5, "atol": 1e-8}),
        ("Float32 finite values within tolerance", False,
         {"left": [1.0, 2.0], "right": [1.0, 2.0], "dtype": "Float32",
          "frame": False, "rtol": 1e-5, "atol": 1e-8}),
        ("assert_frame_equal finite values within explicit tolerance", False,
         {"left": [1.0, None], "right": [1.0005, None], "dtype": "Float64",
          "frame": True, "rtol": 1e-3, "atol": 1e-6}),
        ("NaN values match across series", False,
         {"left": [float("nan"), 1.0], "right": [float("nan"), 1.0],
          "dtype": "Float64", "frame": False, "rtol": 1e-5, "atol": 1e-8}),
    ]


def observed(p):
    import polars as pl
    from polars.testing import assert_frame_equal, assert_series_equal

    dt = getattr(pl, p["dtype"])
    left = pl.Series("a", p["left"], dtype=dt)
    right = pl.Series("a", p["right"], dtype=dt)
    kw = {"check_exact": False, "rtol": p["rtol"], "atol": p["atol"]}
    if p["frame"]:
        assert_frame_equal(left.to_frame(), right.to_frame(), **kw)
    else:
        assert_series_equal(left, right, **kw)
    return "passed"


def expected(p):
    rtol = p["rtol"]
    atol = p["atol"]
    for left, right in zip(p["left"], p["right"]):
        if left is None and right is None:
            continue
        if (left is None) != (right is None):
            return "raised"
        if math.isnan(left) and math.isnan(right):
            continue
        if math.isnan(left) or math.isnan(right):
            return "raised"
        if left == right:
            continue
        if math.isinf(left) or math.isinf(right):
            return "raised"
        if abs(left - right) > atol + rtol * abs(right):
            return "raised"
    return "passed"
