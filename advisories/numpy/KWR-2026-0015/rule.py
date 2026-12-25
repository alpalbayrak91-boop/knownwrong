import random
import struct

INDEXED_OPS = ("add", "subtract", "multiply", "divide", "true_divide", "floor_divide", "maximum", "minimum", "fmax", "fmin")


def _round_f32(val):
    return struct.unpack("f", struct.pack("f", float(val)))[0]


def _step(op, a, b, is_int, is_f32):
    if op == "add":
        r = a + b
    elif op == "subtract":
        r = a - b
    elif op == "multiply":
        r = a * b
    elif op in ("divide", "true_divide"):
        r = a / b
    elif op == "floor_divide":
        r = a // b
    elif op in ("maximum", "fmax"):
        r = a if a >= b else b
    else:
        r = a if a <= b else b
    if is_int:
        return int(r)
    return _round_f32(r) if is_f32 else float(r)


def sample(rng: random.Random):
    op = rng.choice(INDEXED_OPS + ("bitwise_or",))
    if op in ("divide", "true_divide"):
        dtype = rng.choice(["float64", "float32"])
    elif op == "bitwise_or":
        dtype = rng.choice(["int64", "int32"])
    elif op == "subtract":
        dtype = rng.choice(["float64", "float32", "int64", "int32"])
    else:
        dtype = rng.choice(["float64", "float32", "int64", "int32", "uint64", "uint32"])

    if rng.random() < 0.8:
        b_dtype = dtype
    elif op == "bitwise_or":
        dtype, b_dtype = rng.choice([("int64", "int32"), ("int32", "int64")])
    else:
        choices = [("float64", "float32"), ("float32", "float64")]
        if op not in ("divide", "true_divide"):
            choices.append(("int64", "int32"))
        dtype, b_dtype = rng.choice(choices)

    is_2d = rng.random() < 0.12
    n = rng.randint(1, 6)
    is_int = "int" in dtype
    if is_int:
        x = [[rng.randint(4, 12) for _ in range(2)] for _ in range(n)] if is_2d else [rng.randint(4, 12) for _ in range(n)]
    else:
        x = [[float(rng.randint(2, 10)) for _ in range(2)] for _ in range(n)] if is_2d else [float(rng.randint(2, 10)) for _ in range(n)]

    idx_kind = rng.choice(["ndarray", "ndarray", "list", "tuple", "scalar"])
    if idx_kind == "scalar":
        idx = rng.randint(-n, n - 1)
    else:
        k = rng.randint(1, 4)
        if rng.random() < 0.65:
            idx = [rng.randint(-n, n - 1) for _ in range(k)]
        else:
            idx = [rng.randint(0, n - 1) for _ in range(k)]

    def draw_val():
        if "int" in b_dtype:
            if op in ("maximum", "fmax"):
                return rng.choice([2, 10, 16])
            if op in ("minimum", "fmin"):
                return rng.choice([1, 2, 15])
            if op == "floor_divide":
                return rng.choice([1, 2, 3])
            if rng.random() < 0.12 and not b_dtype.startswith("uint"):
                return rng.choice([0, 1, -1])
            return rng.choice([0, 1, 2, 3, 4])
        if op in ("maximum", "fmax"):
            return rng.choice([1.0, 12.0, 15.0])
        if op in ("minimum", "fmin"):
            return rng.choice([0.5, 1.0, 14.0])
        if op in ("divide", "true_divide", "floor_divide"):
            return rng.choice([1.0, 2.0, 4.0])
        return rng.choice([0.0, 1.0, -1.0, 2.0, 4.0])

    if not is_2d and idx_kind != "scalar" and rng.random() < 0.25:
        v = [draw_val() for _ in range(len(idx))]
    else:
        v = draw_val()
    return {"op": op, "dtype": dtype, "b_dtype": b_dtype, "x": x, "idx": idx, "v": v, "idx_kind": idx_kind}


def applies(p):
    if p["op"] not in INDEXED_OPS:
        return False
    if p["dtype"] != p["b_dtype"]:
        return False
    if p["x"] and isinstance(p["x"][0], list):
        return False
    if p["idx_kind"] == "scalar":
        return False
    idx = list(p["idx"])
    if not any(i < 0 for i in idx):
        return False
    is_int = "int" in p["dtype"]
    is_f32 = p["dtype"] == "float32"
    conv = int if is_int else (_round_f32 if is_f32 else float)
    vs = [conv(val) for val in p["v"]] if isinstance(p["v"], list) else [conv(p["v"])] * len(idx)
    full = [conv(c) for c in p["x"]]
    pos_only = list(full)
    n = len(full)
    for i, v_i in zip(idx, vs):
        j = i + n if i < 0 else i
        full[j] = _step(p["op"], full[j], v_i, is_int, is_f32)
        if i >= 0:
            pos_only[i] = _step(p["op"], pos_only[i], v_i, is_int, is_f32)
    return full != pos_only


def workaround(p):
    import numpy as np

    dt = getattr(np, p["dtype"])
    b_dt = getattr(np, p["b_dtype"])
    x = np.array(p["x"], dtype=dt)
    n = len(x)
    if p["idx_kind"] == "scalar":
        i = int(p["idx"])
        idx = i + n if -n <= i < 0 else i
    else:
        arr_idx = np.asarray(p["idx"], dtype=np.intp)
        idx = np.where((arr_idx < 0) & (arr_idx >= -n), arr_idx + n, arr_idx)
        if p["idx_kind"] == "tuple":
            idx = (idx,)
        elif p["idx_kind"] == "list":
            idx = idx.tolist()
    b = np.array(p["v"], dtype=b_dt) if isinstance(p["v"], list) else b_dt(p["v"])
    getattr(np, p["op"]).at(x, idx, b)
    return x.tolist()
