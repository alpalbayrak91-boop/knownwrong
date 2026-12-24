"""numpy ufunc.at writes out-of-bounds before a->data (dropping updates to a) in
trivial_at_loop (1-D a, matching-dtype b, non-scalar indices, indexed binary ufuncs)
in numpy 1.25.0-1.25.1 (PR #24150)."""


def cases():
    return [
        ("add.at float64 1-D, idx=[-1]", True,
         {"op": "add", "dtype": "float64", "b_dtype": "float64", "x": [1.0, 2.0], "idx": [-1], "v": 1.0, "idx_kind": "ndarray"}),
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
    # Place 1-D x as a slice inside a padded buffer so the negative-index write
    # in 1.25.1 lands in padding instead of corrupting glibc malloc headers.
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
    b = b_dt(p["v"])
    getattr(np, p["op"]).at(x, idx, b)
    return x.tolist()


def _apply_op(op, a, b):
    if op == "add":
        return a + b
    if op == "subtract":
        return a - b
    if op == "multiply":
        return a * b
    if op in ("divide", "true_divide"):
        return a / b
    if op == "floor_divide":
        return a // b
    if op in ("maximum", "fmax"):
        return a if a >= b else b
    if op in ("minimum", "fmin"):
        return a if a <= b else b
    if op == "bitwise_or":
        return a | b
    raise ValueError(op)


def expected(p):
    is_int = p["dtype"].startswith("int")
    conv = int if is_int else float
    v = conv(p["v"])
    idx = [p["idx"]] if p["idx_kind"] == "scalar" else list(p["idx"])
    if p["x"] and isinstance(p["x"][0], list):
        x = [[conv(c) for c in row] for row in p["x"]]
        n = len(x)
        for i in idx:
            j = i + n if i < 0 else i
            x[j] = [_apply_op(p["op"], c, v) for c in x[j]]
        return x
    x = [conv(c) for c in p["x"]]
    n = len(x)
    for i in idx:
        j = i + n if i < 0 else i
        x[j] = _apply_op(p["op"], x[j], v)
    return x
