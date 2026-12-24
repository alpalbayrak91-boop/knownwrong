"""read_csv, read_table, and pd.array silently wrap out-of-range integers."""


def cases():
    return [
        ("c engine UInt8 negative", True,
         {"csv": "x\n-1\n", "dtype": "UInt8"}),
        ("python engine Int8 above max", True,
         {"csv": "x\n128\n", "dtype": "Int8", "engine": "python"}),
        ("c engine Int64 above max", True,
         {"csv": "x\n9223372036854775808\n", "dtype": "Int64"}),
        ("read_table c engine uint8 negative", True,
         {"fn": "read_table", "csv": "x\n-1\n", "dtype": "uint8"}),
        ("pd.array Int64 to UInt8 negative", True,
         {"fn": "array", "val": -1, "src_dtype": "Int64", "dtype": "UInt8"}),
        ("UInt8 at max boundary", False,
         {"csv": "x\n255\n", "dtype": "UInt8"}),
        ("Int64 at max boundary", False,
         {"csv": "x\n9223372036854775807\n", "dtype": "Int64"}),
        ("pd.array Int64 to Int8 in range", False,
         {"fn": "array", "val": -128, "src_dtype": "Int64", "dtype": "Int8"}),
    ]


def expected(p):
    if p.get("fn") == "array":
        return int(p["val"])
    return int(p["csv"].splitlines()[1])


def observed(p):
    from io import StringIO
    import pandas as pd

    fn = p.get("fn", "read_csv")
    if fn == "array":
        arr = pd.array([p["val"]], dtype=p["src_dtype"])
        res = pd.array(arr, dtype=p["dtype"])
        return int(res[0])
    kwargs = {"dtype": {"x": p["dtype"]}}
    if "engine" in p:
        kwargs["engine"] = p["engine"]
    df = getattr(pd, fn)(StringIO(p["csv"]), **kwargs)
    return int(df["x"].iloc[0])
