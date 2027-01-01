import math
import struct


def _is_na(v):
    return v is None or (isinstance(v, float) and math.isnan(v))


def applies(p):
    dtype = p["dtype"]
    if dtype not in ("Float64", "Float32"):
        return False
    if p["method"] == "first" and p.get("ascending", True):
        return False
    vals = p["values"]
    if not any(_is_na(v) for v in vals):
        return False
    non_null = []
    for v in vals:
        if not _is_na(v):
            fv = float(v)
            if dtype == "Float32":
                fv = struct.unpack("f", struct.pack("f", fv))[0]
            non_null.append(fv)
    u = sorted(set(non_null))
    return any(u[i + 1] - u[i] <= 1e-13 for i in range(len(u) - 1))


def workaround(p):
    import pandas as pd

    asc = p.get("ascending", True)
    r = pd.Series(p["values"], dtype=p["dtype"]).astype("float64").rank(method=p["method"], ascending=asc)
    return [None if missing else float(v) for v, missing in zip(r.tolist(), r.isna().tolist())]
