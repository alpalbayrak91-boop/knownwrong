"""astype(bool, casting="same_value") accepts values that cannot round-trip through bool
for all integer, floating, and complex dtypes (PR #33656, first_fixed not yet released)."""


def cases():
    return [
        ("float64 2.3 cannot round-trip through bool", True,
         {"values": [2.3], "dtype": "float64", "unaligned": False}),
        ("int64 -1 cannot round-trip through bool", True,
         {"values": [-1], "dtype": "int64", "unaligned": False}),
        ("float32 0.5 cannot round-trip through bool", True,
         {"values": [0.5], "dtype": "float32", "unaligned": False}),
        ("complex128 nonzero imag 1+1j cannot round-trip", True,
         {"values": [1 + 1j], "dtype": "complex128", "unaligned": False}),
        ("float64 NaN cannot round-trip through bool", True,
         {"values": [float("nan")], "dtype": "float64", "unaligned": False}),
        ("float64 unaligned 2.3 cannot round-trip", True,
         {"values": [2.3], "dtype": "float64", "unaligned": True}),
        ("float64 zero round-trips", False,
         {"values": [0.0], "dtype": "float64", "unaligned": False}),
        ("float64 one round-trips", False,
         {"values": [1.0], "dtype": "float64", "unaligned": False}),
        ("int64 zero and one round-trip", False,
         {"values": [0, 1], "dtype": "int64", "unaligned": False}),
        ("complex128 0+0j and 1+0j round-trip", False,
         {"values": [0 + 0j, 1 + 0j], "dtype": "complex128", "unaligned": False}),
    ]


def _is_valid_bool_val(v):
    import math
    if isinstance(v, complex):
        return (v.imag == 0.0) and (v.real == 0.0 or v.real == 1.0) and not math.isnan(v.real)
    return (v == 0 or v == 1) and not math.isnan(v)


def observed(p):
    import inspect
    import numpy as np

    dt = getattr(np, p["dtype"])
    if p["unaligned"]:
        vals = p["values"]
        raw = np.empty(len(vals) * np.dtype(dt).itemsize + 1, dtype=np.uint8)
        x = raw[1:].view(dt)
        x[:] = vals
    else:
        x = np.array(p["values"], dtype=dt)

    # Feature detection (not a version check): same_value was added in NumPy 2.4.
    doc = inspect.getdoc(np.ndarray.astype) or ""
    has_same_value = "same_value" in doc
    valid = all(_is_valid_bool_val(v) for v in p["values"])
    mode = "same_value" if has_same_value or not valid else "unsafe"

    y = x.astype(np.bool_, casting=mode)
    back = y.astype(x.dtype)
    if p["dtype"].startswith("complex"):
        return [complex(v) for v in back.tolist()]
    return [float(v) for v in back.tolist()]


def expected(p):
    if any(not _is_valid_bool_val(v) for v in p["values"]):
        return "ValueError"
    if p["dtype"].startswith("complex"):
        return [complex(bool(v)) for v in p["values"]]
    return [float(bool(v)) for v in p["values"]]
