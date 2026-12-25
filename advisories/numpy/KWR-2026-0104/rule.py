import random


def _leaf_count(spec):
    if isinstance(spec, list):
        return sum(_leaf_count(f) for f in spec)
    if isinstance(spec, tuple):
        if len(spec) == 3:
            shape = spec[2] if isinstance(spec[2], tuple) else (spec[2],)
            n = 1
            for d in shape:
                n *= d
            return _leaf_count(spec[1]) * n
        return _leaf_count(spec[1])
    return 1


def _has_buggy_subarray(spec):
    if isinstance(spec, list):
        return any(_has_buggy_subarray(f) for f in spec)
    if isinstance(spec, tuple):
        sub = spec[1]
        if len(spec) == 3:
            shape = spec[2] if isinstance(spec[2], tuple) else (spec[2],)
            if len(shape) == 1 and shape[0] >= 1 and isinstance(sub, list) and _leaf_count(sub) >= 2:
                return True
        if isinstance(sub, list):
            return _has_buggy_subarray(sub)
    return False


def sample(rng: random.Random):
    kind = rng.choice([
        "nested_2f",
        "nested_3f",
        "nested_1f_sub",
        "wrapped_outer_sub",
        "deep_wrapped_sub",
        "nested_1f_scalar",
        "nested_no_sub",
        "plain_sub",
        "plain_2d_sub",
        "flat",
    ])
    length = rng.choice([1, 2, 3])
    has_code = rng.choice([True, False])
    delim = rng.choice([None, ",", "\t"])
    ndmin = rng.choice([0, 1, 2])
    n_rows = rng.choice([1, 2, 3])

    dtype = [("code", "int")] if has_code else []
    if kind == "nested_2f":
        dtype.append(("points", [("x", "float"), ("y", "float")], (length,)))
    elif kind == "nested_3f":
        dtype.append(("points", [("x", "float"), ("y", "float"), ("z", "int")], (length,)))
    elif kind == "nested_1f_sub":
        dtype.append(("pts", [("v", "float", (2,))], (length,)))
    elif kind == "wrapped_outer_sub":
        dtype.append(("outer", [("points", [("x", "float"), ("y", "float")], (length,))]))
    elif kind == "deep_wrapped_sub":
        dtype.append(("outer", [("mid", [("pts", [("x", "float"), ("y", "float")], (length,))]), ("tag", "float")]))
    elif kind == "nested_1f_scalar":
        dtype.append(("pts", [("x", "float")], (length,)))
    elif kind == "nested_no_sub":
        dtype.append(("pt", [("x", "float"), ("y", "float")]))
    elif kind == "plain_sub":
        dtype.append(("vals", "float", (length * 2,)))
    elif kind == "plain_2d_sub":
        dtype.append(("mat", "float", (2, 2)))
    else:
        for i in range(max(2, length * 2)):
            dtype.append((f"f{i}", "float"))

    ncols = _leaf_count(dtype)
    sep = delim if delim is not None else " "
    lines = []
    for r in range(n_rows):
        vals = []
        if has_code:
            vals.append(str(rng.randint(1, 50)))
        start_idx = 1 if has_code else 0
        base = rng.randint(1, 20)
        for c in range(ncols - start_idx):
            vals.append(str(base + c + r * 2))
        lines.append(sep.join(vals))
    return {"text": "\n".join(lines) + "\n", "delimiter": delim, "ndmin": ndmin, "dtype": dtype}


def applies(p):
    return _has_buggy_subarray(p["dtype"])


def workaround(p):
    import numpy as np

    def _leaf_types(spec):
        if isinstance(spec, list):
            out = []
            for f in spec:
                out.extend(_leaf_types(f))
            return out
        if isinstance(spec, tuple):
            if len(spec) == 3:
                shape = spec[2] if isinstance(spec[2], tuple) else (spec[2],)
                n = 1
                for d in shape:
                    n *= d
                return _leaf_types(spec[1]) * n
            return _leaf_types(spec[1])
        return [spec]

    def _assign_rec(dst, flat_row, col_idx):
        if dst.dtype.names is not None:
            for name in dst.dtype.names:
                sub_dt = dst.dtype.fields[name][0]
                if sub_dt.subdtype is not None:
                    arr_view = dst[name]
                    for idx in np.ndindex(arr_view.shape):
                        if arr_view.dtype.names is not None:
                            col_idx = _assign_rec(arr_view[idx], flat_row, col_idx)
                        else:
                            arr_view[idx] = flat_row[f"c{col_idx}"]
                            col_idx += 1
                elif sub_dt.names is not None:
                    col_idx = _assign_rec(dst[name], flat_row, col_idx)
                else:
                    dst[name] = flat_row[f"c{col_idx}"]
                    col_idx += 1
        return col_idx

    def _flatten(value):
        if isinstance(value, np.ndarray):
            out = []
            for elem in value.flat:
                out.extend(_flatten(elem))
            return out
        if isinstance(value, np.void):
            out = []
            for name in value.dtype.names:
                out.extend(_flatten(value[name]))
            return out
        return [float(value)]

    target_dt = np.dtype(p["dtype"])
    flat_dt = np.dtype([(f"c{i}", t) for i, t in enumerate(_leaf_types(p["dtype"]))])
    flat_arr = np.loadtxt(
        p["text"].splitlines(),
        dtype=flat_dt,
        delimiter=p["delimiter"],
        ndmin=p["ndmin"],
    )
    flat_1d = np.atleast_1d(flat_arr).reshape(-1)
    out = np.empty(flat_1d.shape, dtype=target_dt)
    for i in range(len(flat_1d)):
        _assign_rec(out[i], flat_1d[i], 0)
    return [_flatten(row) for row in out]
