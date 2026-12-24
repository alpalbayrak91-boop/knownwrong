"""scipy.linalg.inv and solve misroute complex symmetric matrices with SPD Hermitian part to Cholesky in 1.17.0."""


def cases():
    a_issue = [[182.56985285 - 64.28859483j, -177.24879835 + 11.0780499j],
               [-177.24879835 + 11.0780499j, 177.24879835 - 11.0780499j]]
    a_small = [[4.0 + 1.0j, 1.0 - 2.0j],
               [1.0 - 2.0j, 3.0 + 0.5j]]
    a_3x3 = [[5.0 + 1.0j, 1.0 + 2.0j, 0.5 - 1.0j],
             [1.0 + 2.0j, 6.0 - 1.0j, 2.0 + 0.5j],
             [0.5 - 1.0j, 2.0 + 0.5j, 7.0 + 2.0j]]
    a_indef = [[-4.0 + 1.0j, 1.0 - 2.0j],
               [1.0 - 2.0j, -3.0 + 0.5j]]
    a_diag = [[2.0 + 1.0j, 0.0],
              [0.0, 3.0 - 2.0j]]
    a_herm = [[4.0 + 0.0j, 1.0 - 2.0j],
              [1.0 + 2.0j, 3.0 + 0.0j]]
    b2 = [1.0 + 0.5j, -2.0 + 1.0j]
    return [
        ("inv 2x2 complex128 symmetric, H(A) SPD", True,
         {"fn": "inv", "a": a_issue, "dtype": "complex128", "assume_a": None, "lower": False}),
        ("inv 3x3 complex64 symmetric, H(A) SPD, lower=True", True,
         {"fn": "inv", "a": a_3x3, "dtype": "complex64", "assume_a": None, "lower": True}),
        ("solve 2x2 complex128 symmetric, H(A) SPD", True,
         {"fn": "solve", "a": a_small, "b": b2, "dtype": "complex128", "assume_a": None, "lower": False}),
        ("inv complex symmetric with indefinite H(A) falls back to sytrf near miss", False,
         {"fn": "inv", "a": a_indef, "dtype": "complex128", "assume_a": None, "lower": False}),
        ("inv complex symmetric diagonal takes diagonal fast path near miss", False,
         {"fn": "inv", "a": a_diag, "dtype": "complex128", "assume_a": None, "lower": False}),
        ("inv complex symmetric with explicit assume_a='sym' near miss", False,
         {"fn": "inv", "a": a_small, "dtype": "complex128", "assume_a": "sym", "lower": False}),
        ("solve complex Hermitian near miss", False,
         {"fn": "solve", "a": a_herm, "b": b2, "dtype": "complex128", "assume_a": None, "lower": False}),
    ]


def _solve_gauss(a, rhs_cols):
    n = len(a)
    m = len(rhs_cols[0])
    aug = [[complex(a[i][j]) for j in range(n)] + [complex(rhs_cols[i][k]) for k in range(m)] for i in range(n)]
    for col in range(n):
        piv = max(range(col, n), key=lambda r: abs(aug[r][col]))
        aug[col], aug[piv] = aug[piv], aug[col]
        d = aug[col][col]
        for j in range(col, n + m):
            aug[col][j] /= d
        for r in range(n):
            if r != col:
                f = aug[r][col]
                for j in range(col, n + m):
                    aug[r][j] -= f * aug[col][j]
    return [row[n:] for row in aug]


def expected(p):
    a = p["a"]
    n = len(a)
    if p["fn"] == "solve":
        rhs = [[v] for v in p["b"]]
        sol = _solve_gauss(a, rhs)
        return [complex(row[0]) for row in sol]
    eye = [[1.0 if i == j else 0.0 for j in range(n)] for i in range(n)]
    return _solve_gauss(a, eye)


def observed(p):
    import numpy as np
    from scipy.linalg import inv, solve

    dtype = np.dtype(p["dtype"])
    a = np.array(p["a"], dtype=dtype)
    kw = {"lower": p["lower"]}
    if p.get("assume_a") is not None:
        kw["assume_a"] = p["assume_a"]
    if p["fn"] == "solve":
        b = np.array(p["b"], dtype=dtype)
        y = solve(a, b, **kw)
        return [complex(v) for v in y.tolist()]
    y = inv(a, **kw)
    return [[complex(v) for v in row] for row in y.tolist()]


def same(a, b):
    if isinstance(a, list):
        return len(a) == len(b) and all(same(x, y) for x, y in zip(a, b))
    return abs(a - b) <= 1e-4 * max(1.0, abs(b))
