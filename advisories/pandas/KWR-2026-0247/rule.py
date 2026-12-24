"""Condition and workaround for KWR-2026-0247."""

_BOUNDS = {
    "Int8": (-128, 127),
    "Int16": (-32768, 32767),
    "Int32": (-2147483648, 2147483647),
    "Int64": (-(2 ** 63), 2 ** 63 - 1),
    "UInt8": (0, 255),
    "UInt16": (0, 65535),
    "UInt32": (0, 4294967295),
    "UInt64": (0, 2 ** 64 - 1),
    "int8": (-128, 127),
    "int16": (-32768, 32767),
    "int32": (-2147483648, 2147483647),
    "int64": (-(2 ** 63), 2 ** 63 - 1),
    "uint8": (0, 255),
    "uint16": (0, 65535),
    "uint32": (0, 4294967295),
    "uint64": (0, 2 ** 64 - 1),
}

_NULLABLE = ["Int8", "Int16", "Int32", "Int64", "UInt8", "UInt16", "UInt32", "UInt64"]
_ALL_DTYPES = list(_BOUNDS.keys())


def sample(rng):
    fn = rng.choice(["read_csv", "read_table", "array"])
    if fn == "array":
        dtype = rng.choice(_NULLABLE)
        lo, hi = _BOUNDS[dtype]
        if dtype == "Int64":
            src_dtype = "UInt64"
            val = rng.choice([0, 2 ** 63 - 1, 2 ** 63, 2 ** 63 + 5])
        elif dtype == "UInt64":
            src_dtype = "Int64"
            val = rng.choice([-1, -50, 0, 100])
        else:
            src_dtype = "Int64"
            val = rng.choice([lo - 1, lo - 10, lo, 0, hi, hi + 1, hi + 10])
        return {"fn": "array", "val": val, "src_dtype": src_dtype, "dtype": dtype}

    dtype = rng.choice(_ALL_DTYPES)
    engine = rng.choice(["c", "python"])
    if dtype == "int64":
        engine = "python"
    lo, hi = _BOUNDS[dtype]
    candidates = [lo, hi]
    if lo > -(2 ** 63):
        candidates.extend([lo - 1, lo - 7])
    if hi < 2 ** 64 - 1:
        candidates.extend([hi + 1, hi + 7])
    val = rng.choice(candidates)
    return {"fn": fn, "csv": f"x\n{val}\n", "dtype": dtype, "engine": engine}


def applies(p):
    val = int(p["val"]) if p.get("fn") == "array" else int(p["csv"].splitlines()[1])
    dtype = p["dtype"]
    if dtype == "int64" and p.get("fn") != "array" and p.get("engine", "c") == "c":
        if 2 ** 63 <= val <= 2 ** 64 - 1:
            return False
    lo, hi = _BOUNDS[dtype]
    return val < lo or val > hi


def workaround(p):
    from io import StringIO
    import pandas as pd

    fn = p.get("fn", "read_csv")
    if fn == "array":
        arr = pd.array([p["val"]], dtype=p["src_dtype"])
        return int(arr[0])
    kwargs = {"dtype": {"x": str}}
    if "engine" in p:
        kwargs["engine"] = p["engine"]
    df = getattr(pd, fn)(StringIO(p["csv"]), **kwargs)
    return int(df["x"].iloc[0])
