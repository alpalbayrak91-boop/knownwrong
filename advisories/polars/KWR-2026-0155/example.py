import polars as pl
from polars.testing import assert_series_equal

actual = pl.Series("rate", [1.0, 2.0])
expected = pl.Series("rate", [1.0, float("inf")])
# Affected releases silently pass:
try:
    assert_series_equal(actual, expected)
    print("passed")
except AssertionError:
    print("raised")
# Workaround: check_exact=True rejects the mismatch:
try:
    assert_series_equal(actual, expected, check_exact=True)
    print("passed")
except AssertionError:
    print("raised")
