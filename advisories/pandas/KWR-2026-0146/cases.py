"""pandas isin() matches distinct 64-bit integers beyond 2**53 in magnitude when promoted through float64."""


def cases():
    return [
        ("Series int64 vs uint64 array, distinct above 2**53", True,
         {"api": "series", "values": [635554097106142143], "dtype": "int64",
          "targets": [635554097106142079], "target_dtype": "uint64"}),
        ("DataFrame uint64 vs int64 array, at 2**53", True,
         {"api": "dataframe", "values": [9007199254740993, 9007199254740995], "dtype": "uint64",
          "targets": [9007199254740992], "target_dtype": "int64"}),
        ("Index int64 vs float64 array, at 2**53", True,
         {"api": "index", "values": [9007199254740993], "dtype": "int64",
          "targets": [9007199254740992.0], "target_dtype": "float64"}),
        ("Series Int64 negative vs float32 array, below -2**53", True,
         {"api": "series", "values": [-9007199254740993], "dtype": "Int64",
          "targets": [-9007199254740992.0], "target_dtype": "float32"}),
        ("Series Float64 vs int64 array, at 2**53", True,
         {"api": "series", "values": [9007199254740992.0], "dtype": "Float64",
          "targets": [9007199254740993], "target_dtype": "int64"}),
        ("Series UInt64 vs int64 array, distinct above 2**53", True,
         {"api": "series", "values": [635554097106142143], "dtype": "UInt64",
          "targets": [635554097106142079], "target_dtype": "int64"}),
        ("int64 vs uint64 array, exact match above 2**53", False,
         {"api": "series", "values": [635554097106142143], "dtype": "int64",
          "targets": [635554097106142143], "target_dtype": "uint64"}),
        ("int64 vs uint64 array, distinct below 2**53", False,
         {"api": "series", "values": [1000000000000001], "dtype": "int64",
          "targets": [1000000000000002], "target_dtype": "uint64"}),
        ("int64 vs int64 array, same signedness is exact", False,
         {"api": "series", "values": [635554097106142143], "dtype": "int64",
          "targets": [635554097106142079], "target_dtype": "int64"}),
    ]


def _raw_array(vals, dtype):
    import numpy as np
    low = dtype.lower()
    if low == "uint64":
        return np.array(vals, dtype=np.uint64)
    if low == "int64":
        return np.array(vals, dtype=np.int64)
    if low == "uint32":
        return np.array(vals, dtype=np.uint32)
    if low == "int32":
        return np.array(vals, dtype=np.int32)
    if low == "float32":
        return np.array(vals, dtype=np.float32)
    return np.array(vals, dtype=np.float64)


def observed(p):
    import pandas as pd
    api = p.get("api", "series")
    dtype = p["dtype"]
    raw_v = _raw_array(p["values"], dtype)
    targets = _raw_array(p["targets"], p["target_dtype"])
    if api == "series":
        res = pd.Series(raw_v, dtype=dtype).isin(targets).tolist()
    elif api == "dataframe":
        res = pd.DataFrame({"a": pd.Series(raw_v, dtype=dtype)}).isin(targets)["a"].tolist()
    elif api == "index":
        res = pd.Index(raw_v, dtype=dtype).isin(targets).tolist()
    else:
        raise ValueError(api)
    return [bool(x) for x in res]


def expected(p):
    # Exact mathematical equality between numbers (ints and exact finite floats).
    out = []
    for v in p["values"]:
        hit = False
        for t in p["targets"]:
            if isinstance(v, float) and isinstance(t, int):
                if v.is_integer() and int(v) == t:
                    hit = True
                    break
            elif isinstance(v, int) and isinstance(t, float):
                if t.is_integer() and v == int(t):
                    hit = True
                    break
            else:
                if v == t:
                    hit = True
                    break
        out.append(hit)
    return out
