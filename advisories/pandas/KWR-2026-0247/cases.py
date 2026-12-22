"""pandas.read_csv silently wraps out-of-range integers into nullable integer dtypes."""


def cases():
    return [
        ("UInt8 negative", True, {"csv": "x\n-1\n", "dtype": "UInt8"}),
        ("UInt8 above max", True, {"csv": "x\n257\n", "dtype": "UInt8"}),
        ("Int64 above max", True, {"csv": "x\n9223372036854775808\n", "dtype": "Int64"}),
        ("Int8 below min", True, {"csv": "x\n-129\n", "dtype": "Int8"}),
        ("UInt8 at max boundary", False, {"csv": "x\n255\n", "dtype": "UInt8"}),
        ("UInt8 at min boundary", False, {"csv": "x\n0\n", "dtype": "UInt8"}),
        ("Int64 at max boundary", False, {"csv": "x\n9223372036854775807\n", "dtype": "Int64"}),
        ("Int8 at min boundary", False, {"csv": "x\n-128\n", "dtype": "Int8"}),
    ]


def expected(p):
    # A CSV integer field denotes its exact mathematical integer, not a residue
    # modulo the dtype width. In-range fields must be returned unchanged. An
    # out-of-range field has no valid value in the requested dtype, so fixed
    # pandas raises; the exact integer here detects the old silent wraparound,
    # such as UInt8 turning -1 into 255 or Int8 turning -129 into 127.
    return int(p["csv"].splitlines()[1])


def observed(p):
    from io import StringIO
    import pandas as pd
    df = pd.read_csv(StringIO(p["csv"]), dtype={"x": p["dtype"]})
    return int(df["x"].iloc[0])
