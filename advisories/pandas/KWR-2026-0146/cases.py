"""pandas isin() matches distinct 64-bit integers above 2**53 when promoted through float64."""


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


def observed(p):
    import numpy as np
    import pandas as pd
    api = p.get("api", "series")
    targets = np.array(p["targets"], dtype=p["target_dtype"])
    if api == "series":
        res = pd.Series(p["values"], dtype=p["dtype"]).isin(targets).tolist()
    elif api == "dataframe":
        res = pd.DataFrame({"a": pd.Series(p["values"], dtype=p["dtype"])}).isin(targets)["a"].tolist()
    elif api == "index":
        res = pd.Index(p["values"], dtype=p["dtype"]).isin(targets).tolist()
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
