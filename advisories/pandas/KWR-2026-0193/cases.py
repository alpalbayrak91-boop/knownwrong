"""NDFrame.take consolidates without clearing _item_cache, leaving .at writing to a stale Series."""


def cases():
    return [
        ("object split blocks, cached column, mask, .at", True,
         {"dtype": "object", "split": True, "diff_dtype": False, "cache": True,
          "trigger": "mask", "write": "at", "read": "to_numpy", "old": "a", "new": "A"}),
        ("int64 split blocks, cached column, take, .at", True,
         {"dtype": "int64", "split": True, "diff_dtype": False, "cache": True,
          "trigger": "take", "write": "at", "read": "iloc", "old": 1, "new": 99}),
        ("float64 split blocks, cached column, iloc list, .at", True,
         {"dtype": "float64", "split": True, "diff_dtype": False, "cache": True,
          "trigger": "iloc_list", "write": "at", "read": "to_numpy", "old": 1.5, "new": 9.5}),
        ("different dtypes cannot consolidate together", False,
         {"dtype": "object", "split": True, "diff_dtype": True, "cache": True,
          "trigger": "mask", "write": "at", "read": "to_numpy", "old": "a", "new": "A"}),
        ("no take-based selection before .at", False,
         {"dtype": "int64", "split": True, "diff_dtype": False, "cache": True,
          "trigger": "none", "write": "at", "read": "to_numpy", "old": 1, "new": 99}),
        ("assigning with .loc instead of .at", False,
         {"dtype": "object", "split": True, "diff_dtype": False, "cache": True,
          "trigger": "mask", "write": "loc", "read": "to_numpy", "old": "a", "new": "A"}),
    ]


def _make_df(p):
    import pandas as pd

    dtype = p["dtype"]
    c1 = [p["old"], p["old"]]
    if dtype == "object":
        c2 = ["k", "k"]
    elif dtype == "int64":
        c2 = [10, 10]
    elif dtype == "bool":
        c2 = [True, True]
    else:
        c2 = [10.0, 10.0]
    if p["split"]:
        df = pd.DataFrame({"c1": pd.Series(c1, dtype=dtype)})
        if p.get("diff_dtype", False):
            other_dtype = "int64" if dtype != "int64" else "float64"
            df["c2"] = pd.Series([10, 10], dtype=other_dtype)
        else:
            df["c2"] = pd.Series(c2, dtype=dtype)
    else:
        df = pd.DataFrame({"c1": pd.Series(c1, dtype=dtype), "c2": pd.Series(c2, dtype=dtype)})
    return df


def observed(p):
    df = _make_df(p)
    if p["cache"]:
        _ = df["c1"]
    trig = p["trigger"]
    if trig == "mask":
        _ = df[df["c2"] == df["c2"].iloc[0]]
    elif trig == "take":
        _ = df.take([0])
    elif trig == "iloc_list":
        _ = df.iloc[[0]]
    elif trig == "loc_mask":
        _ = df.loc[df["c2"] == df["c2"].iloc[0]]
    elif trig == "head":
        _ = df.head(1)

    w = p["write"]
    if w == "at":
        df.at[0, "c1"] = p["new"]
    elif w == "iat":
        df.iat[0, 0] = p["new"]
    elif w == "loc":
        df.loc[0, "c1"] = p["new"]

    r = p.get("read", "to_numpy")
    val = df.iloc[0, 0] if r == "iloc" else df.to_numpy()[0, 0]
    if p["dtype"] == "object":
        return str(val)
    if p["dtype"] == "bool":
        return bool(val)
    return float(val)


def expected(p):
    if p["dtype"] == "object":
        return str(p["new"])
    if p["dtype"] == "bool":
        return bool(p["new"])
    return float(p["new"])
