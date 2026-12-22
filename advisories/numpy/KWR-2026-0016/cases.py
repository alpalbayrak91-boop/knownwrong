"""astype(bool, casting="same_value") accepts values that cannot round-trip."""


def cases():
    return [
        ("float 2.3 cannot round-trip through bool", True,
         {"values": [2.3], "dtype": "float64"}),
        ("negative integer cannot round-trip through bool", True,
         {"values": [-1], "dtype": "int64"}),
        ("fractional float cannot round-trip through bool", True,
         {"values": [0.5], "dtype": "float64"}),
        ("float zero round-trips", False,
         {"values": [0.0], "dtype": "float64"}),
        ("float one round-trips", False,
         {"values": [1.0], "dtype": "float64"}),
        ("integer zero and one round-trip", False,
         {"values": [0, 1], "dtype": "int64"}),
    ]


def observed(p):
    import inspect
    import numpy as np

    x = np.array(p["values"], dtype=p["dtype"])

    # Feature detection, not a version check: same_value was added in NumPy 2.4.
    # Older releases reject that mode for every input. For valid 0/1 inputs only,
    # unsafe expresses the identical round-trip without using an unsupported mode;
    # invalid inputs still request same_value and produce the expected ValueError.
    doc = inspect.getdoc(np.ndarray.astype) or ""
    has_same_value = "same_value" in doc
    valid = all(v == 0 or v == 1 for v in p["values"])
    mode = "same_value" if has_same_value or not valid else "unsafe"

    y = x.astype(np.bool_, casting=mode)
    back = y.astype(x.dtype)
    return [float(v) for v in back.tolist()]


def expected(p):
    # NumPy defines same_value as checking that "the actual values can be
    # round-trip cast without changing value." A bool round-trip can only
    # reproduce exactly 0 or 1; every other source value must raise ValueError.
    if any(v != 0 and v != 1 for v in p["values"]):
        return "ValueError"
    return [float(bool(v)) for v in p["values"]]
