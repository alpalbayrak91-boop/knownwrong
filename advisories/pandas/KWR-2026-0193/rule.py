import random


def sample(rng: random.Random):
    dtype = rng.choice(["object", "int64", "float64", "bool"])
    split = rng.random() < 0.75
    diff_dtype = rng.random() < 0.2
    cache = rng.random() < 0.8
    trigger = rng.choice(["mask", "take", "iloc_list", "loc_mask", "head", "none"])
    write = rng.choice(["at", "at", "at", "iat", "loc"])
    read = rng.choice(["to_numpy", "iloc"])
    same_val = rng.random() < 0.1
    if dtype == "object":
        old = rng.choice(["a", "b", "c"])
        new = old if same_val else rng.choice(["X", "Y", "Z"])
    elif dtype == "int64":
        old = rng.randint(1, 5)
        new = old if same_val else rng.randint(10, 99)
    elif dtype == "bool":
        old = rng.choice([False, True])
        new = old if same_val else (not old)
    else:
        old = float(rng.randint(1, 5)) + 0.5
        new = old if same_val else float(rng.randint(10, 99)) + 0.5
    return {
        "dtype": dtype,
        "split": split,
        "diff_dtype": diff_dtype,
        "cache": cache,
        "trigger": trigger,
        "write": write,
        "read": read,
        "old": old,
        "new": new,
    }


def applies(p):
    return (
        p["split"]
        and not p["diff_dtype"]
        and p["cache"]
        and p["trigger"] in ("mask", "take", "iloc_list", "loc_mask")
        and p["write"] == "at"
        and p["old"] != p["new"]
    )


def workaround(p):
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

    df = df.copy()
    df.at[0, "c1"] = p["new"]
    val = df.iloc[0, 0] if p.get("read", "to_numpy") == "iloc" else df.to_numpy()[0, 0]
    if p["dtype"] == "object":
        return str(val)
    if p["dtype"] == "bool":
        return bool(val)
    return float(val)
