"""numpy.array_split uses len(ary) instead of shape[axis] for rectangular nested
lists/tuples when axis % ndim != 0 (PR #33140, first_fixed not yet released)."""


def cases():
    a23 = [[1, 2, 3], [4, 5, 6]]
    a32 = [[1, 2], [3, 4], [5, 6]]
    a234 = [[[i * 12 + j * 4 + k for k in range(4)] for j in range(3)] for i in range(2)]
    return [
        ("2x3 list, axis=1, n=2", True, {"ary": a23, "spec": 2, "axis": 1, "kind": "list"}),
        ("2x3 list, axis=-1, n=2", True, {"ary": a23, "spec": 2, "axis": -1, "kind": "list"}),
        ("3x2 list (rows > cols), axis=1, n=2", True, {"ary": a32, "spec": 2, "axis": 1, "kind": "list"}),
        ("2x3 tuple, axis=1, n=2", True, {"ary": a23, "spec": 2, "axis": 1, "kind": "tuple"}),
        ("2x3 list, axis=1, split indices [1, 2]", True, {"ary": a23, "spec": [1, 2], "axis": 1, "kind": "list"}),
        ("2x3x4 list, axis=2, n=3", True, {"ary": a234, "spec": 3, "axis": 2, "kind": "list"}),
        ("2x3 ndarray, axis=1, n=2", False, {"ary": a23, "spec": 2, "axis": 1, "kind": "ndarray"}),
        ("2x3 list, axis=0, n=2", False, {"ary": a23, "spec": 2, "axis": 0, "kind": "list"}),
        ("2x2 square list, axis=1, n=2", False, {"ary": [[1, 2], [3, 4]], "spec": 2, "axis": 1, "kind": "list"}),
        ("3x2 list, axis=1, n=3 (slices clamp to empty)", False, {"ary": a32, "spec": 3, "axis": 1, "kind": "list"}),
    ]


def _to_tuple(x):
    return tuple(_to_tuple(v) for v in x) if isinstance(x, list) else x


def observed(p):
    import numpy as np

    if p["kind"] == "ndarray":
        ary = np.asarray(p["ary"])
    elif p["kind"] == "tuple":
        ary = _to_tuple(p["ary"])
    else:
        ary = p["ary"]
    parts = np.array_split(ary, p["spec"], axis=p["axis"])
    return [part.tolist() for part in parts]


def _shape(x):
    s = []
    cur = x
    while isinstance(cur, list):
        s.append(len(cur))
        cur = cur[0] if cur else None
    return tuple(s)


def _slice_axis(x, axis, start, stop):
    if axis == 0:
        return [row if not isinstance(row, list) else _copy(row) for row in x[start:stop]]
    return [_slice_axis(sub, axis - 1, start, stop) for sub in x]


def _copy(x):
    return [_copy(v) for v in x] if isinstance(x, list) else x


def expected(p):
    ary, spec, axis = p["ary"], p["spec"], p["axis"]
    shape = _shape(ary)
    ax = axis % len(shape)
    length = shape[ax]
    if isinstance(spec, int):
        n = spec
        q, r = divmod(length, n)
        sizes = [q + (1 if i < r else 0) for i in range(n)]
        pts = [0]
        for sz in sizes:
            pts.append(pts[-1] + sz)
    else:
        pts = [0] + list(spec) + [length]
    return [_slice_axis(ary, ax, pts[i], pts[i + 1]) for i in range(len(pts) - 1)]
