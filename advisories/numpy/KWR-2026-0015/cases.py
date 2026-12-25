"""numpy ufunc.at writes out-of-bounds before a->data (dropping updates to a) in
trivial_at_loop (1-D a, matching-dtype scalar or 1-D b, non-scalar indices, indexed
binary ufuncs) in numpy 1.25.0-1.25.1 (PR #24150)."""

import struct


def _round_f32(val):
    return struct.unpack("f", struct.pack("f", float(val)))[0]


def cases():
    return [
        ("add.at float64 1-D, idx=[-1]", True,
         {"op": "add", "dtype": "float64", "b_dtype": "float64", "x": [1.0, 2.0], "idx": [-1], "v": 1.0, "idx_kind": "ndarray"}),
        ("add.at float64 1-D with 1-D operand b, idx=[-1, 0]", True,
         {"op": "add", "dtype": "float64", "b_dtype": "float64", "x": [10.0, 20.0, 30.0], "idx": [-1, 0], "v": [5.0, 7.0], "idx_kind": "ndarray"}),
        ("multiply.at float64 1-D, idx=[-2]", True,
         {"op": "multiply", "dtype": "float64", "b_dtype": "float64", "x": [1.0, 3.0, 5.0], "idx": [-2], "v": 2.0, "idx_kind": "ndarray"}),
        ("divide.at float64 1-D, idx=[-1]", True,
         {"op": "divide", "dtype": "float64", "b_dtype": "float64", "x": [2.0, 4.0, 6.0], "idx": [-1], "v": 2.0, "idx_kind": "list"}),
        ("maximum.at int64 1-D, idx=[-1, 0]", True,
         {"op": "maximum", "dtype": "int64", "b_dtype": "int64", "x": [1, 2, 3], "idx": [-1, 0], "v": 10, "idx_kind": "ndarray"}),
        ("add.at float32 matching b_dtype, idx=[-1]", True,
         {"op": "add", "dtype": "float32", "b_dtype": "float32", "x": [1.0, 2.0, 3.0], "idx": [-1], "v": 1.0, "idx_kind": "ndarray"}),
        ("add.at scalar negative index", False,
         {"op": "add", "dtype": "float64", "b_dtype": "float64", "x": [1.0, 2.0], "idx": -1, "v": 1.0, "idx_kind": "scalar"}),
        ("add.at non-negative index array", False,
         {"op": "add", "dtype": "float64", "b_dtype": "float64", "x": [0.0, 0.0, 0.0], "idx": [0, 2], "v": 2.0, "idx_kind": "ndarray"}),
        ("add.at float32 with float64 b (cast avoids trivial loop)", False,
         {"op": "add", "dtype": "float32", "b_dtype": "float64", "x": [1.0, 2.0, 3.0], "idx": [-1], "v": 1.0, "idx_kind": "ndarray"}),
        ("add.at 2-D target array", False,
         {"op": "add", "dtype": "float64", "b_dtype": "float64", "x": [[1.0, 2.0], [3.0, 4.0]], "idx": [-1], "v": 1.0, "idx_kind": "ndarray"}),
        ("bitwise_or.at int64 (no contiguous_indexed_loop)", False,
         {"op": "bitwise_or", "dtype": "int64", "b_dtype": "int64", "x": [1, 2, 3], "idx": [-1], "v": 4, "idx_kind": "ndarray"}),
    ]


def observed(p):
    import numpy as np

    dt = getattr(np, p["dtype"])
    b_dt = getattr(np, p["b_dtype"])
    raw = np.array(p["x"], dtype=dt)
    if raw.ndim == 1:
        pad = len(raw) + 2
        buf = np.zeros(pad + len(raw), dtype=dt)
        buf[pad:] = raw
        x = buf[pad:]
    else:
        x = raw
    if p["idx_kind"] == "scalar":
        idx = int(p["idx"])
    elif p["idx_kind"] == "list":
        idx = list(p["idx"])
    elif p["idx_kind"] == "tuple":
        idx = (np.array(p["idx"], dtype=np.intp),)
    else:
        idx = np.array(p["idx"], dtype=np.intp)
    if isinstance(p["v"], list):
        b = np.array(p["v"], dtype=b_dt)
    else:
        b = b_dt(p["v"])
    getattr(np, p["op"]).at(x, idx, b)
    return x.tolist()


def _apply_op(op, a, b, is_int, is_f32):
    if op == "add":
        res = a + b
    elif op == "subtract":
        res = a - b
    elif op == "multiply":
        res = a * b
    elif op in ("divide", "true_divide"):
        res = a / b
    elif op == "floor_divide":
        res = a // b
    elif op in ("maximum", "fmax"):
        res = a if a >= b else b
    elif op in ("minimum", "fmin"):
        res = a if a <= b else b
    elif op == "bitwise_or":
        res = a | b
    else:
        raise ValueError(op)
    if is_int:
        return int(res)
    if is_f32:
        return _round_f32(res)
    return float(res)


def expected(p):
    is_int = "int" in p["dtype"]
    is_f32 = p["dtype"] == "float32"
    conv = int if is_int else (_round_f32 if is_f32 else float)
    b_is_int = "int" in p["b_dtype"]
    b_is_f32 = p["b_dtype"] == "float32"
    b_conv = int if b_is_int else (_round_f32 if b_is_f32 else float)
    idx = [p["idx"]] if p["idx_kind"] == "scalar" else list(p["idx"])
    if isinstance(p["v"], list):
        vs = [b_conv(val) for val in p["v"]]
    else:
        vs = [b_conv(p["v"])] * len(idx)

    if p["x"] and isinstance(p["x"][0], list):
        x = [[conv(c) for c in row] for row in p["x"]]
        n = len(x)
        for i, v_i in zip(idx, vs):
            j = i + n if i < 0 else i
            x[j] = [_apply_op(p["op"], c, v_i, is_int, is_f32) for c in x[j]]
        return x
    x = [conv(c) for c in p["x"]]
    n = len(x)
    for i, v_i in zip(idx, vs):
        j = i + n if i < 0 else i
        x[j] = _apply_op(p["op"], x[j], v_i, is_int, is_f32)
    return x
