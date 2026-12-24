"""pinvh reciprocates spurious nonzero SYEVR/HEEVR eigenvalues of singular Hermitian matrices."""


def cases():
    p3 = [[1.0, -1.0, 0.0], [-1.0, 2.0, -1.0], [0.0, -1.0, 1.0]]
    p3_int = [[1, -1, 0], [-1, 2, -1], [0, -1, 1]]
    w3_f32 = [[6.25, -2.5, -3.75], [-2.5, 5.0, -2.5], [-3.75, -2.5, 6.25]]
    p3_cplx = [[1.0, 1.0j, 0.0], [-1.0j, 2.0, 1.0j], [0.0, -1.0j, 1.0]]
    g3_c64 = [[6 + 0j, 1 + 4j, -3 - 1j], [1 - 4j, 9 + 0j, -6 + 0j], [-3 + 1j, -6 + 0j, 6 + 0j]]
    return [
        ("3x3 path Laplacian, float64, default cutoff", True,
         {"a": p3, "dtype": "float64", "lower": True, "return_rank": False, "rtol": None, "atol": None}),
        ("3x3 path Laplacian times 3 (non-power-of-two), return_rank=True", True,
         {"a": [[3.0 * v for v in row] for row in p3], "dtype": "float64",
          "lower": False, "return_rank": True, "rtol": None, "atol": None}),
        ("3x3 integer path Laplacian promoted to float64", True,
         {"a": p3_int, "dtype": "int64", "lower": True, "return_rank": True, "rtol": None, "atol": None}),
        ("3x3 weighted cycle Laplacian, float32, lower=False", True,
         {"a": w3_f32, "dtype": "float32", "lower": False, "return_rank": False, "rtol": None, "atol": None}),
        ("3x3 unitary-conjugated path Laplacian, complex128", True,
         {"a": p3_cplx, "dtype": "complex128", "lower": True, "return_rank": True, "rtol": None, "atol": None}),
        ("3x3 rank-2 Gram matrix, complex64, lower=True", True,
         {"a": g3_c64, "dtype": "complex64", "lower": True, "return_rank": True, "rtol": None, "atol": None}),
        ("explicit rtol=1e-12 filters spurious zero eigenvalue", False,
         {"a": p3, "dtype": "float64", "lower": True, "return_rank": True, "rtol": 1e-12, "atol": None}),
        ("explicit atol=1e-12 filters spurious zero eigenvalue", False,
         {"a": [[3.0 * v for v in row] for row in p3], "dtype": "float64",
          "lower": True, "return_rank": False, "rtol": None, "atol": 1e-12}),
        ("zero matrix near miss", False,
         {"a": [[0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]], "dtype": "float64",
          "lower": True, "return_rank": True, "rtol": None, "atol": None}),
        ("nonsingular shifted Hermitian matrix near miss", False,
         {"a": [[2.0, -1.0, 0.0], [-1.0, 3.0, -1.0], [0.0, -1.0, 2.0]], "dtype": "float64",
          "lower": True, "return_rank": True, "rtol": None, "atol": None}),
    ]


def _exact_rank(mat):
    n = len(mat)
    m = [[complex(v) for v in row] for row in mat]
    r = 0
    for col in range(n):
        piv = max(range(r, n), key=lambda i: abs(m[i][col]))
        if abs(m[piv][col]) <= 1e-9:
            continue
        m[r], m[piv] = m[piv], m[r]
        d = m[r][col]
        for j in range(col, n):
            m[r][j] /= d
        for i in range(n):
            if i != r:
                f = m[i][col]
                for j in range(col, n):
                    m[i][j] -= f * m[r][j]
        r += 1
    return r


def observed(p):
    import numpy as np
    from scipy.linalg import pinvh

    dtype = np.dtype(p["dtype"])
    a = np.array(p["a"], dtype=dtype)
    res = pinvh(a, atol=p.get("atol"), rtol=p.get("rtol"),
                lower=p.get("lower", True), return_rank=p.get("return_rank", False))
    if p.get("return_rank"):
        ap, rk = res
    else:
        ap, rk = res, None
    a64 = a.astype(np.complex128 if np.iscomplexobj(a) else np.float64)
    p64 = ap.astype(np.complex128 if np.iscomplexobj(ap) else np.float64)
    e1 = float(np.max(np.abs(a64 @ p64 @ a64 - a64)))
    e2 = float(np.max(np.abs(p64 @ a64 @ p64 - p64)))
    e3 = float(np.max(np.abs((a64 @ p64) - (a64 @ p64).conj().T)))
    e4 = float(np.max(np.abs((p64 @ a64) - (p64 @ a64).conj().T)))
    err = max(e1, e2, e3, e4)
    if rk is not None:
        true_rk = int(p["true_rank"]) if "true_rank" in p else _exact_rank(p["a"])
        err = max(err, float(abs(int(rk) - true_rk)))
    return err


def expected(p):
    return 0.0


def same(a, b):
    return abs(a - b) <= 1e-3
