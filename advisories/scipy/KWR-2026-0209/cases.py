"""scipy.linalg.eigh and eigvalsh ignore type=2 and type=3 in 1.5.0 and 1.5.1, solving type=1 instead."""


def cases():
    a = [[4.0, 1.0, 0.5],
         [1.0, 3.0, 0.2],
         [0.5, 0.2, 2.0]]
    b = [[2.0, 0.3, 0.0],
         [0.3, 1.5, 0.1],
         [0.0, 0.1, 1.0]]
    diagonal_b = [[2.0, 0.0, 0.0],
                  [0.0, 1.5, 0.0],
                  [0.0, 0.0, 3.0]]
    identity_b = [[1.0, 0.0, 0.0],
                  [0.0, 1.0, 0.0],
                  [0.0, 0.0, 1.0]]
    return [
        ("eigh type=2, full b", True, {"fn": "eigh", "a": a, "b": b, "type": 2, "driver": None, "lower": True}),
        ("eigh type=3, full b, gvd", True, {"fn": "eigh", "a": a, "b": b, "type": 3, "driver": "gvd", "lower": False}),
        ("eigh type=2, diagonal b, gvx", True, {"fn": "eigh", "a": a, "b": diagonal_b, "type": 2, "driver": "gvx", "lower": True}),
        ("eigvalsh type=2, full b", True, {"fn": "eigvalsh", "a": a, "b": b, "type": 2, "driver": None, "lower": True}),
        ("eigvalsh type=3, commuting 2*I b", True,
         {"fn": "eigvalsh", "a": a, "b": [[2.0, 0.0, 0.0], [0.0, 2.0, 0.0], [0.0, 0.0, 2.0]],
          "type": 3, "driver": None, "lower": True}),
        ("eigh type=1, full b", False, {"fn": "eigh", "a": a, "b": b, "type": 1, "driver": None, "lower": True}),
        ("eigvalsh type=1, diagonal b", False, {"fn": "eigvalsh", "a": a, "b": diagonal_b, "type": 1, "driver": None, "lower": True}),
        ("eigh type=2, identity b", False, {"fn": "eigh", "a": a, "b": identity_b, "type": 2, "driver": None, "lower": True}),
    ]


def matmul(x, y):
    return [[sum(x[i][k] * y[k][j] for k in range(len(y)))
             for j in range(len(y[0]))]
            for i in range(len(x))]


def _eigh_residual(a, b, t, w, v):
    if t == 1:
        lhs = matmul(a, v)
        rhs = matmul(b, v)
    elif t == 2:
        lhs = matmul(a, matmul(b, v))
        rhs = v
    else:
        lhs = matmul(b, matmul(a, v))
        rhs = v
    residual = 0.0
    for i in range(len(lhs)):
        for j in range(len(lhs[0])):
            residual = max(residual, abs(lhs[i][j] - w[j] * rhs[i][j]))
    return float(residual)


def _eigvalsh_power_residual(a, b, t, w):
    n = len(a)
    if t in (2, 3):
        m = matmul(a, b)
    else:
        aug = [[complex(b[i][j]) for j in range(n)] + [complex(a[i][j]) for j in range(n)] for i in range(n)]
        for col in range(n):
            piv = max(range(col, n), key=lambda r: abs(aug[r][col]))
            aug[col], aug[piv] = aug[piv], aug[col]
            d = aug[col][col]
            for j in range(col, 2 * n):
                aug[col][j] /= d
            for r in range(n):
                if r != col:
                    f = aug[r][col]
                    for j in range(col, 2 * n):
                        aug[r][j] -= f * aug[col][j]
        m = [row[n:] for row in aug]
    m2 = matmul(m, m)
    tr1 = sum(m[i][i] for i in range(n)).real
    tr2 = sum(m2[i][i] for i in range(n)).real
    err1 = abs(sum(w) - tr1)
    err2 = abs(sum(x * x for x in w) - tr2)
    return float(max(err1, err2 / max(1.0, abs(tr2))))


def observed(p):
    import numpy as np
    import scipy.linalg

    dtype = np.dtype(p.get("dtype", "float64"))
    a = np.array(p["a"], dtype=dtype)
    b = np.array(p["b"], dtype=dtype)
    t = p["type"]
    kw = {"type": t, "lower": p.get("lower", True)}
    if p.get("driver") is not None:
        kw["driver"] = p["driver"]
    if p.get("fn", "eigh") == "eigvalsh":
        w = scipy.linalg.eigvalsh(a, b, **kw).tolist()
        return _eigvalsh_power_residual(p["a"], p["b"], t, w)
    w, v = scipy.linalg.eigh(a, b, **kw)
    return _eigh_residual(p["a"], p["b"], t, w.tolist(), v.tolist())


def expected(p):
    return 0.0


def same(a, b):
    return abs(a - b) < 1e-4
