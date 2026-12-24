import random

INDEXED_OPS = ("add", "subtract", "multiply", "divide", "true_divide", "floor_divide", "maximum", "minimum", "fmax", "fmin")


def sample(rng: random.Random):
    op = rng.choice(INDEXED_OPS + ("bitwise_or",))
    if op in ("divide", "true_divide"):
        dtype = rng.choice(["float64", "float32"])
    elif op == "bitwise_or":
        dtype = rng.choice(["int64", "int32"])
    else:
        dtype = rng.choice(["float64", "float32", "int64", "int32"])
    if rng.random() < 0.8:
        b_dtype = dtype
    else:
        b_dtype = "float64" if dtype == "float32" else ("int64" if dtype == "int32" else "float32")
    is_2d = rng.random() < 0.15
    n = rng.randint(2, 5)
    if dtype.startswith("int"):
        x = [[rng.randint(2, 8) for _ in range(2)] for _ in range(n)] if is_2d else [rng.randint(2, 8) for _ in range(n)]
        v = rng.choice([2, 3, 10]) if op in ("maximum", "fmax") else (rng.choice([-2, 0, 1]) if op in ("minimum", "fmin") else rng.choice([2, 3, 4]))
    else:
        x = [[float(rng.randint(2, 8)) for _ in range(2)] for _ in range(n)] if is_2d else [float(rng.randint(2, 8)) for _ in range(n)]
        v = rng.choice([10.0, 12.0]) if op in ("maximum", "fmax") else (rng.choice([0.0, 1.0]) if op in ("minimum", "fmin") else rng.choice([2.0, 4.0]))
    idx_kind = rng.choice(["ndarray", "ndarray", "list", "tuple", "scalar"])
    if idx_kind == "scalar":
        idx = rng.choice([-1, -2, 0, 1])
    else:
        k = rng.randint(1, 3)
        if rng.random() < 0.65:
            idx = [rng.randint(-n, n - 1) for _ in range(k)]
        else:
            idx = [rng.randint(0, n - 1) for _ in range(k)]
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
    neg = [i for i in p["idx"] if i < 0]
    if not neg:
        return False
    pos_set = {i for i in p["idx"] if i >= 0}
    n = len(p["x"])
    v = p["v"]
    for i in neg:
        j = i + n
        val = p["x"][j]
        if p["op"] in ("maximum", "fmax"):
            if v > val and j not in pos_set:
                return True
        elif p["op"] in ("minimum", "fmin"):
            if v < val and j not in pos_set:
                return True
        else:
            return True
    return False


def workaround(p):
    import numpy as np

    dt = getattr(np, p["dtype"])
    b_dt = getattr(np, p["b_dtype"])
    x = np.array(p["x"], dtype=dt)
    if p["idx_kind"] == "scalar":
        idx = int(p["idx"]) % len(x)
    else:
        idx = np.asarray(p["idx"], dtype=np.intp) % len(x)
    getattr(np, p["op"]).at(x, idx, b_dt(p["v"]))
    return x.tolist()
