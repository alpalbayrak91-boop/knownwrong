"""numpy.matmul returns uninitialized values when BLAS GEMM receives a Fortran-strided
output buffer in numpy 2.3.0, including broadcast batched products (PR #29179)."""


def nested_arange(shape, start=0.0):
    if len(shape) == 1:
        return [start + i for i in range(shape[0])]
    block = 1
    for n in shape[1:]:
        block *= n
    return [nested_arange(shape[1:], start + i * block) for i in range(shape[0])]


def _shape(x):
    s = []
    cur = x
    while isinstance(cur, list):
        s.append(len(cur))
        cur = cur[0] if cur else None
    return tuple(s)


def _bcast_batch(sa, sb):
    ba, bb = sa[:-2], sb[:-2]
    nd = max(len(ba), len(bb))
    pa = (1,) * (nd - len(ba)) + ba
    pb = (1,) * (nd - len(bb)) + bb
    return tuple(max(x, y) for x, y in zip(pa, pb))


def cases():
    small_a = [[[1.0, 2.0], [3.0, 4.0]], [[5.0, 6.0], [7.0, 8.0]]]
    small_b = [[[1.0, 0.0], [0.0, 1.0]], [[2.0, 1.0], [1.0, 3.0]]]
    return [
        ("issue example: 3D float64, four batches, order='F'", True,
         {"a": nested_arange((4, 2, 3)), "b": nested_arange((4, 3, 5)),
          "dtype": "float64", "order": "F", "out_kind": None, "f_inputs": False}),
        ("broadcast 2D @ 3D float64, four batches, order='F'", True,
         {"a": nested_arange((2, 3)), "b": nested_arange((4, 3, 5)),
          "dtype": "float64", "order": "F", "out_kind": None, "f_inputs": False}),
        ("2D float64 with row-strided Fortran out (no order='F')", True,
         {"a": nested_arange((2, 3)), "b": nested_arange((3, 5)),
          "dtype": "float64", "order": None, "out_kind": "F_strided", "f_inputs": False}),
        ("3D float32, two batches, order='F'", True,
         {"a": small_a, "b": small_b,
          "dtype": "float32", "order": "F", "out_kind": None, "f_inputs": False}),
        ("3D float64, F-ordered inputs with order='A'", True,
         {"a": small_a, "b": small_b,
          "dtype": "float64", "order": "A", "out_kind": None, "f_inputs": True}),
        ("3D complex128, two batches, out=F-contiguous", True,
         {"a": [[[1 + 1j, 2.0], [3.0, 4 + 1j]], [[5.0, 6 - 1j], [7.0, 8.0]]],
          "b": [[[1.0, 2j], [0.0, 1.0]], [[2.0, 1.0], [1j, 3.0]]],
          "dtype": "complex128", "order": None, "out_kind": "F", "f_inputs": False}),
        ("3D float64, two batches, order='C'", False,
         {"a": small_a, "b": small_b,
          "dtype": "float64", "order": "C", "out_kind": None, "f_inputs": False}),
        ("2D float64, order='F' without strided out", False,
         {"a": [[1.0, 2.0], [3.0, 4.0]], "b": [[1.0, 0.0], [0.0, 1.0]],
          "dtype": "float64", "order": "F", "out_kind": None, "f_inputs": False}),
        ("3D int64, two batches, order='F'", False,
         {"a": small_a, "b": small_b,
          "dtype": "int64", "order": "F", "out_kind": None, "f_inputs": False}),
        ("3D float64, single batch, order='F'", False,
         {"a": [[[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]]],
          "b": [[[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]]],
          "dtype": "float64", "order": "F", "out_kind": None, "f_inputs": False}),
        ("3D float64, m=1 (gemv path), order='F'", False,
         {"a": nested_arange((4, 1, 3)), "b": nested_arange((4, 3, 5)),
          "dtype": "float64", "order": "F", "out_kind": None, "f_inputs": False}),
    ]


def _to_plain(x, dt_name):
    if isinstance(x, list):
        return [_to_plain(v, dt_name) for v in x]
    if dt_name.startswith("complex"):
        return complex(x)
    if dt_name == "int64":
        return int(x)
    return float(x)


def observed(p):
    import numpy as np

    dt = getattr(np, p["dtype"])
    a = np.array(p["a"], dtype=dt)
    b = np.array(p["b"], dtype=dt)
    if p["f_inputs"]:
        a = np.asfortranarray(a)
        b = np.asfortranarray(b)
    batch_shape = np.broadcast_shapes(a.shape[:-2], b.shape[:-2])
    out_shape = batch_shape + (a.shape[-2], b.shape[-1])
    out_kind = p["out_kind"]
    if out_kind == "F":
        out = np.zeros(out_shape, dtype=dt, order="F")
        res = np.matmul(a, b, out=out)
    elif out_kind == "F_strided":
        buf_shape = out_shape[:-2] + (out_shape[-2] * 2, out_shape[-1] * 2)
        buf = np.zeros(buf_shape, dtype=dt, order="F")
        idx = (slice(None),) * (len(out_shape) - 2) + (slice(None, None, 2), slice(None, None, 2))
        res = np.matmul(a, b, out=buf[idx])
    elif out_kind == "C_strided":
        buf_shape = out_shape[:-2] + (out_shape[-2] * 2, out_shape[-1] * 2)
        buf = np.zeros(buf_shape, dtype=dt, order="C")
        idx = (slice(None),) * (len(out_shape) - 2) + (slice(None, None, 2), slice(None, None, 2))
        res = np.matmul(a, b, out=buf[idx])
    elif p["order"] is not None:
        res = np.matmul(a, b, order=p["order"])
    else:
        res = np.matmul(a, b)
    return res.tolist()


def _get_mat(arr, orig_batch, bcast_idx):
    offset = len(bcast_idx) - len(orig_batch)
    cur = arr
    for axis_i, d in enumerate(orig_batch):
        idx = 0 if d == 1 else bcast_idx[offset + axis_i]
        cur = cur[idx]
    return cur


def expected(p):
    def mm2(ai, bi):
        m, k, n = len(ai), len(bi), len(bi[0])
        return [[sum(ai[r][j] * bi[j][c] for j in range(k)) for c in range(n)] for r in range(m)]

    sa, sb = _shape(p["a"]), _shape(p["b"])
    bshape = _bcast_batch(sa, sb)
    if not bshape:
        return _to_plain(mm2(p["a"], p["b"]), p["dtype"])

    def build(prefix, rem):
        if not rem:
            ai = _get_mat(p["a"], sa[:-2], prefix)
            bi = _get_mat(p["b"], sb[:-2], prefix)
            return mm2(ai, bi)
        return [build(prefix + (i,), rem[1:]) for i in range(rem[0])]

    return _to_plain(build((), bshape), p["dtype"])
