import random
import struct


def _as_f32(v: float) -> float:
    return struct.unpack("f", struct.pack("f", v))[0]


def sample(rng: random.Random):
    scale = rng.choice([1.0, 1e-6, 1e-13, 1e-14, 1e-20])
    values = [rng.choice([1.0, 2.0, 3.0, 5.0, -4.0, 7.5]) * scale * rng.choice([1, 1, 10]) for _ in range(rng.randint(2, 6))]
    if rng.random() < 0.75:
        values.insert(rng.randrange(len(values) + 1), None)
    return {
        "dtype": rng.choice(["Float64", "Float64", "Float32", "Float32", "float64", "float32"]),
        "method": rng.choice(["average", "min", "max", "dense", "first"]),
        "ascending": rng.choice([True, False]),
        "values": values,
    }


def applies(p):
    asc = p.get("ascending", True)
    if p["dtype"] not in ("Float64", "Float32") or None not in p["values"]:
        return False
    if p["method"] == "first" and asc:
        return False
    conv = _as_f32 if p["dtype"] == "Float32" else float
    known = sorted(conv(v) for v in p["values"] if v is not None)
    return any(a != b and b - a <= 1e-13 for a, b in zip(known, known[1:]))


def workaround(p):
    import pandas as pd

    asc = p.get("ascending", True)
    r = pd.Series(p["values"], dtype=p["dtype"]).astype("float64").rank(method=p["method"], ascending=asc)
    return [None if missing else float(v) for v, missing in zip(r.tolist(), r.isna().tolist())]
