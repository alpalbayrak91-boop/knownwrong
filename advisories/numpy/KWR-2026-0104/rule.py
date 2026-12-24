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


def sample(rng: random.Random):
    kind = rng.choice([
        "nested_2f",
        "nested_3f",
        "nested_1f_sub",
        "nested_1f_scalar",
        "nested_no_sub",
        "plain_sub",
        "flat",
    ])
    length = rng.choice([1, 2, 3])
    has_code = rng.choice([True, False])
    delim = rng.choice([None, ","])
    ndmin = rng.choice([0, 1])
    n_rows = rng.choice([1, 2, 3])
    if n_rows == 1:
        ndmin = 1

    dtype = [("code", "int")] if has_code else []
    if kind == "nested_2f":
        dtype.append(("points", [("x", "float"), ("y", "float")], (length,)))
    elif kind == "nested_3f":
        dtype.append(("points", [("x", "float"), ("y", "float"), ("z", "float")], (length,)))
    elif kind == "nested_1f_sub":
        dtype.append(("pts", [("v", "float", (2,))], (length,)))
    elif kind == "nested_1f_scalar":
        dtype.append(("pts", [("x", "float")], (length,)))
    elif kind == "nested_no_sub":
        dtype.append(("pt", [("x", "float"), ("y", "float")]))
    elif kind == "plain_sub":
        dtype.append(("vals", "float", (length * 2,)))
    else:
        for i in range(length * 2):
            dtype.append((f"f{i}", "float"))

    ncols = _leaf_count(dtype)
    sep = "," if delim == "," else " "
    lines = []
    for r in range(n_rows):
        vals = []
        if has_code:
            vals.append(str(rng.randint(1, 50)))
        start_idx = 1 if has_code else 0
        base = rng.randint(1, 20)
        for c in range(ncols - start_idx):
            vals.append(str(base + c + r * 0.5))
        lines.append(sep.join(vals))
    return {"text": "\n".join(lines) + "\n", "delimiter": delim, "ndmin": ndmin, "dtype": dtype}


def applies(p):
    for field in p["dtype"]:
        if len(field) == 3:
            sub = field[1]
            if isinstance(sub, list) and _leaf_count(sub) >= 2:
                return True
    return False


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
    arr = np.atleast_1d(flat_arr.view(target_dt))
    return [_flatten(row) for row in arr.reshape(-1)]
