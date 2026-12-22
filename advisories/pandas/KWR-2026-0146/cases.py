"""pandas Series.isin matches distinct 64-bit integers above 2**53 when targets are a numpy array of the opposite signedness."""


def cases():
    return [
        ("int64 vs uint64 array, distinct above 2**53", True,
         {"values": [635554097106142143], "dtype": "int64", "targets": [635554097106142079], "target_dtype": "uint64"}),
        ("int64 vs uint64 array, two values, one match", True,
         {"values": [9007199254740993, 9007199254740995], "dtype": "int64",
          "targets": [9007199254740992], "target_dtype": "uint64"}),
        ("int64 vs uint64 array, distinct above 2**53, second pair", True,
         {"values": [9007199254740993], "dtype": "int64", "targets": [9007199254740992], "target_dtype": "uint64"}),
        ("int64 vs uint64 array, exact match above 2**53", False,
         {"values": [635554097106142143], "dtype": "int64", "targets": [635554097106142143], "target_dtype": "uint64"}),
        ("int64 vs uint64 array, distinct below 2**53", False,
         {"values": [1000000000000001], "dtype": "int64", "targets": [1000000000000002], "target_dtype": "uint64"}),
        ("UInt64 vs int64 array, distinct below 2**53", False,
         {"values": [1000000000000001], "dtype": "UInt64", "targets": [1000000000000002], "target_dtype": "int64"}),
        ("int64 vs int64 array, same signedness is exact", False,
         {"values": [635554097106142143], "dtype": "int64", "targets": [635554097106142079], "target_dtype": "int64"}),
    ]


def observed(p):
    import numpy as np
    import pandas as pd
    s = pd.Series(p["values"], dtype=p["dtype"])
    targets = np.array(p["targets"], dtype=p["target_dtype"])
    return [bool(x) for x in s.isin(targets).tolist()]


def expected(p):
    # isin is plain set membership: a value is in the result iff it equals one of the
    # targets exactly. Python ints compare exactly, so no precision is lost here.
    targets = set(p["targets"])
    return [v in targets for v in p["values"]]
