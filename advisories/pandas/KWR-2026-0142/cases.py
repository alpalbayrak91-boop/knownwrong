"""pandas isin() on uint64/UInt64 matches distinct integers that round to the same float64.

Before the fix, a plain Python collection of 64-bit integers passed to isin() was inferred
as int64 or float64, upcasting the comparison with uint64/UInt64 to float64. Distinct integers
that round to the same float64 (starting at 2**53) were treated as equal.
"""


def cases():
    big = 1378774140726870442
    return [
        ("Series uint64, list, differs in low bits", True,
         {"api": "series", "dtype": "uint64", "container": "list",
          "values": [big], "candidates": [1378774140726870528]}),
        ("Series UInt64, tuple, at 2**53", True,
         {"api": "series", "dtype": "UInt64", "container": "tuple",
          "values": [2 ** 53], "candidates": [2 ** 53 + 1]}),
        ("Index UInt64, set, at 2**53", True,
         {"api": "index", "dtype": "UInt64", "container": "set",
          "values": [2 ** 53], "candidates": [2 ** 53 + 1]}),
        ("DataFrame uint64, set, differs by 80", True,
         {"api": "dataframe", "dtype": "uint64", "container": "set",
          "values": [big, 2 ** 63 + 1], "candidates": [1378774140726870522]}),
        ("Index uint64, list, differs in low bits", True,
         {"api": "index", "dtype": "uint64", "container": "list",
          "values": [big], "candidates": [1378774140726870528]}),
        ("candidate equals the value exactly", False,
         {"api": "series", "dtype": "uint64", "container": "list",
          "values": [big], "candidates": [big]}),
        ("uint64 ndarray avoids int64/float64 inference", False,
         {"api": "series", "dtype": "uint64", "container": "uint64_array",
          "values": [big], "candidates": [1378774140726870528]}),
        ("int64 Series is unaffected", False,
         {"api": "series", "dtype": "int64", "container": "list",
          "values": [big], "candidates": [1378774140726870528]}),
        ("small uint64 values are exact in float64", False,
         {"api": "series", "dtype": "uint64", "container": "list",
          "values": [1, 2, 3], "candidates": [2, 4]}),
    ]


def _wrap_candidates(candidates, container):
    import numpy as np
    if container == "list":
        return list(candidates)
    if container == "tuple":
        return tuple(candidates)
    if container == "set":
        return set(candidates)
    if container == "uint64_array":
        return np.array(candidates, dtype=np.uint64)
    raise ValueError(container)


def _make_values(values, dtype):
    import numpy as np
    import pandas as pd
    if dtype in ("uint64", "UInt64"):
        arr = np.array(values, dtype=np.uint64)
        return pd.Series(arr, dtype=dtype)
    return pd.Series(np.array(values, dtype=np.int64), dtype=dtype)


def observed(p):
    import numpy as np
    import pandas as pd
    cands = _wrap_candidates(p["candidates"], p["container"])
    api = p.get("api", "series")
    dtype = p.get("dtype", "uint64")
    if api == "series":
        res = _make_values(p["values"], dtype).isin(cands).tolist()
    elif api == "dataframe":
        res = pd.DataFrame({"a": _make_values(p["values"], dtype)}).isin(cands)["a"].tolist()
    elif api == "index":
        raw = np.array(p["values"], dtype=np.uint64 if dtype in ("uint64", "UInt64") else np.int64)
        res = pd.Index(raw, dtype=dtype).isin(cands).tolist()
    else:
        raise ValueError(api)
    return [bool(x) for x in res]


def expected(p):
    # isin() is exact membership: element i is True iff values[i] appears in candidates.
    cset = set(p["candidates"])
    return [v in cset for v in p["values"]]
