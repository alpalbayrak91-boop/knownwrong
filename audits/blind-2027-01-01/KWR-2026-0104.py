def _is_struct_spec(spec):
    return (
        isinstance(spec, (list, tuple))
        and len(spec) > 0
        and isinstance(spec[0], (list, tuple))
        and len(spec[0]) >= 2
        and isinstance(spec[0][0], str)
    )


def _shape_size(shape):
    if shape is None:
        return 1
    if isinstance(shape, int):
        return shape
    prod = 1
    for dim in shape:
        prod *= int(dim)
    return prod


def _count_cols(spec):
    if _is_struct_spec(spec):
        total = 0
        for field in spec:
            sub = field[1]
            shape = field[2] if len(field) >= 3 else None
            total += _count_cols(sub) * _shape_size(shape)
        return total
    return 1


def _has_1d_nested_struct(spec):
    if not _is_struct_spec(spec):
        return False
    for field in spec:
        sub = field[1]
        shape = field[2] if len(field) >= 3 else None
        if _is_struct_spec(sub):
            if shape is not None:
                is_1d = (isinstance(shape, int) and shape >= 1) or (
                    isinstance(shape, (list, tuple))
                    and len(shape) == 1
                    and isinstance(shape[0], int)
                    and shape[0] >= 1
                )
                if is_1d and _count_cols(sub) >= 2:
                    return True
            if _has_1d_nested_struct(sub):
                return True
    return False


def applies(p):
    spec = p['dtype']
    if not _has_1d_nested_struct(spec):
        return False
    expected = _count_cols(spec)
    delim = p['delimiter']
    for line in p['text'].splitlines():
        if not line.strip():
            continue
        parts = line.split(delim) if delim is not None else line.split()
        return len(parts) == expected
    return False


def workaround(p):
    import numpy as np

    def _leaf_types(dt):
        if dt.names is not None:
            return [t for name in dt.names for t in _leaf_types(dt.fields[name][0])]
        if dt.subdtype is not None:
            base, shape = dt.subdtype
            n = 1
            for d in shape:
                n *= d
            return _leaf_types(base) * n
        return [dt]

    def _flatten(value):
        if isinstance(value, np.ndarray):
            return [x for elem in value.flat for x in _flatten(elem)]
        if isinstance(value, np.void):
            return [x for name in value.dtype.names for x in _flatten(value[name])]
        return [float(value)]

    target_dt = np.dtype(p["dtype"])
    flat_dt = np.dtype([(f"c{i}", t) for i, t in enumerate(_leaf_types(target_dt))])
    flat_arr = np.loadtxt(
        p["text"].splitlines(),
        dtype=flat_dt,
        delimiter=p["delimiter"],
        ndmin=p["ndmin"],
    )
    out = np.ascontiguousarray(flat_arr).view(target_dt)
    return [_flatten(row) for row in np.atleast_1d(out).reshape(-1)]
