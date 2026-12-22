"""numpy: astype(bool, casting="same_value") accepts values that do not round-trip.

NumPy 2.4 release notes define "same_value" casting as checking that the actual
values can be round-trip cast without changing value.  For a bool destination
only 0 and 1 survive the round trip, so any other value must raise ValueError.
Before the fix the boolean destination skipped the check and silently produced
True.
"""


def cases():
    return [
        ("float 2.3 to bool", True, {"values": [2.3], "dtype": "float64"}),
        ("int -1 to bool", True, {"values": [-1], "dtype": "int64"}),
        ("float 0.5 to bool", True, {"values": [0.5], "dtype": "float64"}),
        ("complex 1+1j to bool", True, {"values": [1 + 1j], "dtype": "complex128"}),
        ("float 0.0 to bool", False, {"values": [0.0], "dtype": "float64"}),
        ("float 1.0 to bool", False, {"values": [1.0], "dtype": "float64"}),
        ("int 0 and 1 to bool", False, {"values": [0, 1], "dtype": "int64"}),
        ("complex 1+0j to bool", False, {"values": [1 + 0j], "dtype": "complex128"}),
    ]


def observed(p):
    import numpy as np
    x = np.array(p["values"], dtype=p["dtype"])
    # On affected releases the cast succeeds silently; on fixed releases it
    # raises ValueError, which the harness records as an error (not equal to
    # the expected round-trip list).
    y = x.astype(np.bool_, casting="same_value")
    # Cast back to the source dtype and report the real part as a float so that
    # complex sources (whose imaginary part is 0 after a bool round trip) work.
    back = y.astype(x.dtype)
    return [float(v.real) if isinstance(v, complex) else float(v) for v in back.tolist()]


def expected(p):
    # "same_value" guarantees the value survives a round trip unchanged.
    # Casting to bool maps 0 -> False and 1 -> True; casting back gives 0.0 or 1.0.
    # Any source value that is not exactly 0 or 1 cannot round-trip, so the
    # documented behaviour is to raise ValueError (the harness treats the raise
    # as a mismatch against this list).
    for v in p["values"]:
        if v != 0 and v != 1:
            return "ValueError"
    return [float(bool(v)) for v in p["values"]]
