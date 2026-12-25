import random
import struct


def sample(rng: random.Random):
    has_time = rng.choice([True, False])
    as_dict = rng.random() < 0.25
    utc = rng.choice([True, False])
    dtype_mode = rng.choice(["float32", "float32", "Float32", "mix_f32_F32", "float64", "int64", "mixed"])
    if dtype_mode == "mix_f32_F32":
        dtypes = {
            "year": rng.choice(["float32", "Float32"]),
            "month": rng.choice(["float32", "Float32"]),
            "day": rng.choice(["float32", "Float32"]),
        }
    elif dtype_mode == "mixed":
        dtypes = {
            "year": rng.choice(["float32", "int16", "int32", "float64"]),
            "month": rng.choice(["float32", "int8", "int16", "int32", "int64"]),
            "day": rng.choice(["float32", "uint8", "int16", "int32", "float64"]),
        }
    else:
        dtypes = {"year": dtype_mode, "month": dtype_mode, "day": dtype_mode}

    n_rows = rng.randint(1, 3)
    rows = []
    for _ in range(n_rows):
        year = rng.choice([1677, 1678, rng.randint(1970, 2035), 2261])
        month = rng.randint(1, 12)
        if year == 1677 and month < 10:
            month = 10
        day = rng.randint(2, 28)
        if has_time:
            rows.append([year, month, day, rng.randint(0, 23), rng.randint(0, 59), rng.randint(0, 59)])
        else:
            rows.append([year, month, day])
    return {
        "as_dict": as_dict,
        "utc": utc,
        "has_time": has_time,
        "dtypes": dtypes,
        "rows": rows,
    }


def _f32(x):
    return struct.unpack("f", struct.pack("f", float(x)))[0]


def applies(p):
    dtypes = p["dtypes"]
    if not all(dtypes[k] in ("float32", "Float32") for k in ("year", "month", "day")):
        return False
    for row in p["rows"]:
        yyyymmdd = 10000 * int(row[0]) + 100 * int(row[1]) + int(row[2])
        if int(_f32(yyyymmdd)) != yyyymmdd:
            return True
    return False


def workaround(p):
    import pandas as pd

    cols = ["year", "month", "day", "hour", "minute", "second"] if p["has_time"] else ["year", "month", "day"]
    if p.get("as_dict", False):
        data = {col: pd.Series([r[i] for r in p["rows"]], dtype="float64") for i, col in enumerate(cols)}
        arg = data
    else:
        arg = pd.DataFrame(p["rows"], columns=cols).astype("float64")
    result = pd.to_datetime(arg, utc=p.get("utc", False))
    return [ts.isoformat() for ts in result]
