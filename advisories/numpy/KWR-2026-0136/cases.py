"""np.unravel_index reuses coordinates in later 8192-element iterator buffers for
intp arrays with ndim >= 2 and trailing dimension 1 (numpy 2.3.0-2.5.1, PR #31985)."""

BOUNDARY = 8192


def cases():
    return [
        ("(N,1) intp, C order, first bad entry", True,
         {"shape": [1000, 1000], "n": BOUNDARY + 2, "pos": BOUNDARY + 1, "layout": "2d1", "order": "C", "dtype": "intp"}),
        ("(N,1) intp, F order, later entry", True,
         {"shape": [1000, 1000], "n": BOUNDARY + 5, "pos": BOUNDARY + 4, "layout": "2d1", "order": "F", "dtype": "intp"}),
        ("(N,1,1) intp, 3D target shape", True,
         {"shape": [10, 100, 100], "n": BOUNDARY + 4, "pos": BOUNDARY + 3, "layout": "3d11", "order": "C", "dtype": "intp"}),
        ("(N/2,2,1) intp, non-trivial leading dims", True,
         {"shape": [1000, 1000], "n": BOUNDARY + 4, "pos": BOUNDARY + 3, "layout": "3d21", "order": "C", "dtype": "intp"}),
        ("(N,1) int64 explicit dtype, C order, crossing boundary", True,
         {"shape": [1000, 1000], "n": BOUNDARY + 6, "pos": BOUNDARY + 5, "layout": "2d1", "order": "C", "dtype": "int64"}),
        ("(N,1) intp, non-contiguous strided", True,
         {"shape": [1000, 1000], "n": BOUNDARY + 4, "pos": BOUNDARY + 3, "layout": "noncontig", "order": "C", "dtype": "intp"}),
        ("(N,1) intp, inside first buffer", False,
         {"shape": [1000, 1000], "n": BOUNDARY, "pos": BOUNDARY - 1, "layout": "2d1", "order": "C", "dtype": "intp"}),
        ("(N,1) intp, buffer start entry 8192", False,
         {"shape": [1000, 1000], "n": BOUNDARY + 1, "pos": BOUNDARY, "layout": "2d1", "order": "C", "dtype": "intp"}),
        ("1-D intp crossing boundary", False,
         {"shape": [1000, 1000], "n": BOUNDARY + 5, "pos": BOUNDARY + 4, "layout": "1d", "order": "C", "dtype": "intp"}),
        ("(N,2) intp crossing boundary", False,
         {"shape": [1000, 1000], "n": BOUNDARY + 4, "pos": BOUNDARY + 3, "layout": "2d2", "order": "C", "dtype": "intp"}),
        ("(N,1) int32 crossing boundary (casts in iter)", False,
         {"shape": [1000, 1000], "n": BOUNDARY + 5, "pos": BOUNDARY + 4, "layout": "2d1", "order": "C", "dtype": "int32"}),
    ]


def observed(p):
    import numpy as np

    dt = getattr(np, p["dtype"])
    n, pos = p["n"], p["pos"]
    layout = p["layout"]
    if layout == "2d1":
        indices = np.arange(n, dtype=dt)[:, None].copy()
    elif layout == "2d1_F":
        indices = np.arange(n, dtype=dt)[:, None].copy(order="F")
    elif layout == "3d11":
        indices = np.arange(n, dtype=dt)[:, None, None].copy()
    elif layout == "3d21":
        indices = np.arange(n, dtype=dt).reshape(-1, 2, 1).copy()
    elif layout == "noncontig":
        indices = np.arange(n * 2, dtype=dt)[::2, None]
    elif layout == "1dN":
        indices = np.arange(n, dtype=dt)[None, :].copy()
    elif layout == "2d2":
        indices = np.arange(n, dtype=dt).reshape(-1, 2).copy()
    else:
        indices = np.arange(n, dtype=dt)

    coords = np.unravel_index(indices, tuple(p["shape"]), order=p["order"])
    return [int(c.ravel()[pos]) for c in coords]


def expected(p):
    val = p["pos"] * 2 if p["layout"] == "noncontig" else p["pos"]
    shape = p["shape"]
    if p["order"] == "C":
        out = []
        rem = val
        for dim in reversed(shape):
            out.append(rem % dim)
            rem //= dim
        out.reverse()
        return out
    out = []
    rem = val
    for dim in shape:
        out.append(rem % dim)
        rem //= dim
    return out
