"""The bilinear discrete Lyapunov solver fails for real a and complex-dtype q."""


def cases():
    return [
        ("bilinear, real a and complex q", True,
         {"a": [[0.0, 0.5], [-0.5, 0.0]],
          "q": [[1.0, 0.2], [0.2, 2.0]],
          "qi": [[0.0, 0.3], [-0.3, 0.0]],
          "complex_q": True, "complex_a": False, "method": "bilinear"}),
        ("bilinear, another real a with non-real eigenvalues", True,
         {"a": [[0.3, -0.2], [0.1, 0.4]],
          "q": [[2.0, 0.5], [0.5, 1.0]],
          "qi": [[0.0, -0.25], [0.25, 0.0]],
          "complex_q": True, "complex_a": False, "method": "bilinear"}),
        ("bilinear, q has complex dtype but zero imaginary part", True,
         {"a": [[0.2, 0.6], [-0.6, 0.2]],
          "q": [[1.0, 0.4], [0.4, 1.5]],
          "qi": [[0.0, 0.0], [0.0, 0.0]],
          "complex_q": True, "complex_a": False, "method": "bilinear"}),
        ("same matrices, but q has real dtype", False,
         {"a": [[0.2, 0.6], [-0.6, 0.2]],
          "q": [[1.0, 0.4], [0.4, 1.5]],
          "complex_q": False, "complex_a": False, "method": "bilinear"}),
        ("same mixed values, but a also has complex dtype", False,
         {"a": [[0.0, 0.5], [-0.5, 0.0]],
          "q": [[1.0, 0.2], [0.2, 2.0]],
          "qi": [[0.0, 0.3], [-0.3, 0.0]],
          "complex_q": True, "complex_a": True, "method": "bilinear"}),
        ("direct method with the same mixed dtypes", False,
         {"a": [[0.3, -0.2], [0.1, 0.4]],
          "q": [[2.0, 0.5], [0.5, 1.0]],
          "qi": [[0.0, -0.25], [0.25, 0.0]],
          "complex_q": True, "complex_a": False, "method": "direct"}),
    ]


def _solve_linear(matrix, rhs):
    # Gaussian elimination with partial pivoting for the small complex system.
    n = len(rhs)
    aug = [list(matrix[i]) + [rhs[i]] for i in range(n)]
    for col in range(n):
        pivot = max(range(col, n), key=lambda r: abs(aug[r][col]))
        aug[col], aug[pivot] = aug[pivot], aug[col]
        for row in range(col + 1, n):
            factor = aug[row][col] / aug[col][col]
            for k in range(col, n + 1):
                aug[row][k] -= factor * aug[col][k]
    solution = [0j] * n
    for row in range(n - 1, -1, -1):
        remainder = sum(aug[row][k] * solution[k]
                        for k in range(row + 1, n))
        solution[row] = (aug[row][n] - remainder) / aug[row][row]
    return solution


def expected(p):
    # SciPy documents the equation as A X A^H - X + Q = 0.  Thus, with
    # row-wise vectorization, the coefficient of X[k,l] in equation (i,j)
    # is A[i,k] * conjugate(A[j,l]), minus one when (k,l) == (i,j).
    a = [[complex(value) for value in row] for row in p["a"]]
    q = [[complex(value) for value in row] for row in p["q"]]
    if p["complex_q"]:
        for i in range(len(q)):
            for j in range(len(q)):
                q[i][j] += 1j * p["qi"][i][j]

    n = len(a)
    matrix = [[0j] * (n * n) for _ in range(n * n)]
    rhs = [0j] * (n * n)
    for i in range(n):
        for j in range(n):
            row = i * n + j
            for k in range(n):
                for ell in range(n):
                    matrix[row][k * n + ell] += (
                        a[i][k] * a[j][ell].conjugate()
                    )
            matrix[row][row] -= 1.0
            rhs[row] = -q[i][j]

    solution = _solve_linear(matrix, rhs)
    return [[solution[i * n + j] for j in range(n)] for i in range(n)]


def observed(p):
    import numpy as np
    from scipy.linalg import solve_discrete_lyapunov

    a = np.array(p["a"], dtype=complex if p["complex_a"] else float)
    q = np.array(p["q"], dtype=float)
    if p["complex_q"]:
        q = q + 1j * np.array(p["qi"], dtype=float)
    x = solve_discrete_lyapunov(a, q, method=p["method"])
    return [[complex(value) for value in row] for row in x.tolist()]


def same(a, b):
    if len(a) != len(b):
        return False
    for row_a, row_b in zip(a, b):
        for x, y in zip(row_a, row_b):
            if abs(x - y) > 1e-7 * max(1.0, abs(y)):
                return False
    return True
