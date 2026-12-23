"""pandas Series.mean() averaged concatenated object-dtype digit strings."""


def cases():
    return [
        ("mean of two digit strings", True,
         {"values": ["1", "2"], "dtype": "object"}),
        ("mean of three multi-digit strings", True,
         {"values": ["10", "20", "30"], "dtype": "object"}),
        ("mean of four digit strings", True,
         {"values": ["4", "5", "6", "7"], "dtype": "object"}),
        ("object-dtype integers are summed numerically", False,
         {"values": [1, 2], "dtype": "object"}),
        ("object-dtype floats are summed numerically", False,
         {"values": [1.5, 2.5], "dtype": "object"}),
        ("the same digit strings parsed as float64", False,
         {"values": ["1", "2"], "dtype": "float64"}),
        ("the same multi-digit strings parsed as float64", False,
         {"values": ["10", "20", "30"], "dtype": "float64"}),
    ]


def observed(p):
    import pandas as pd

    # Explicit object dtype selects the reduction affected by the bug. The
    # numeric-dtype near misses parse the strings during Series construction.
    ser = pd.Series(p["values"], dtype=p["dtype"])
    return float(ser.mean())


def expected(p):
    # The arithmetic mean is the sum of the represented numeric values divided
    # by their count. Digit strings denote integers; string concatenation is
    # not numeric addition. These small values have exact float sums.
    values = [float(value) for value in p["values"]]
    return sum(values) / len(values)
