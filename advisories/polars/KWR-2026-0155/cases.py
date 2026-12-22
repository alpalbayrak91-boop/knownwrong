"""assert_series_equal must reject finite values compared with infinity."""
import math


def cases():
    return [
        ("finite vs inf, default tolerance", True,
         {"left": [1.0], "right": [float("inf")]}),
        ("finite vs inf among otherwise equal values", True,
         {"left": [0.5, 2.0, 3.0], "right": [0.5, float("inf"), 3.0]}),
        ("finite vs -inf", True,
         {"left": [1.0], "right": [float("-inf")]}),
        ("finite vs inf, explicit tolerance", True,
         {"left": [1.0], "right": [float("inf")],
          "rtol": 1e-3, "atol": 1e-6}),
        # Near misses: change the finite/infinite pairing named by the condition.
        ("inf vs inf is equal", False,
         {"left": [float("inf")], "right": [float("inf")]}),
        ("-inf vs -inf is equal", False,
         {"left": [float("-inf")], "right": [float("-inf")]}),
        ("finite values within default tolerance", False,
         {"left": [1.0], "right": [1.0 + 1e-12]}),
        ("finite values within explicit tolerance", False,
         {"left": [1.0], "right": [1.0005], "rtol": 1e-3, "atol": 1e-6}),
    ]


def observed(p):
    import polars as pl
    from polars.testing import assert_series_equal

    kwargs = {"check_names": False}
    if "rtol" in p:
        kwargs["rtol"] = p["rtol"]
        kwargs["atol"] = p["atol"]
    # Returning normally means the assertion passed. A correct rejection raises
    # AssertionError, which is deliberately allowed to propagate.
    assert_series_equal(pl.Series(p["left"]), pl.Series(p["right"]), **kwargs)
    return "passed"


def expected(p):
    # The documentation for check_exact says that when it is False, "values
    # that differ by less than the given tolerance are considered equal".
    # For finite values, tolerance = atol + rtol * abs(right), with defaults
    # rtol=1e-5 and atol=1e-8. A finite number and an infinity have an infinite
    # separation and must not compare equal. IEEE arithmetic also makes the
    # computed tolerance inf in that case, but inf > inf being false is the bug,
    # not evidence of equality. Identical infinities are genuinely equal.
    rtol = p.get("rtol", 1e-5)
    atol = p.get("atol", 1e-8)
    for left, right in zip(p["left"], p["right"]):
        if left == right:
            continue
        if math.isinf(left) or math.isinf(right):
            return "raised"
        if abs(left - right) > atol + rtol * abs(right):
            return "raised"
    return "passed"
