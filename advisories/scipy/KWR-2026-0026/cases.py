"""scipy.linalg.inv takes a Cholesky path for complex symmetric (non-Hermitian) matrices in 1.17.0."""
import cmath


def cases():
    return [
        ("2x2 complex symmetric", True,
         {"a": [[182.56985285 - 64.28859483j, -177.24879835 + 11.0780499j],
                [-177.24879835 + 11.0780499j, 177.24879835 - 11.0780499j]]}),
        ("2x2 complex symmetric, small", True,
         {"a": [[4.0 + 1.0j, 1.0 - 2.0j],
                [1.0 - 2.0j, 3.0 + 0.5j]]}),
        ("3x3 complex symmetric", True,
         {"a": [[5.0 + 1.0j, 1.0 + 2.0j, 0.5 - 1.0j],
                [1.0 + 2.0j, 6.0 - 1.0j, 2.0 + 0.5j],
                [0.5 - 1.0j, 2.0 + 0.5j, 7.0 + 2.0j]]}),
        ("2x2 real symmetric", False,
         {"a": [[4.0, 1.0], [1.0, 3.0]]}),
        ("2x2 complex Hermitian", False,
         {"a": [[4.0 + 0.0j, 1.0 - 2.0j],
                [1.0 + 2.0j, 3.0 + 0.0j]]}),
        ("2x2 complex non-symmetric", False,
         {"a": [[4.0 + 1.0j, 1.0 - 2.0j],
                [2.0 - 2.0j, 3.0 + 0.5j]]}),
    ]


def _det2(m):
    return m[0][0] * m[1][1] - m[0][1] * m[1][0]


def _inv2(m):
    d = _det2(m)
    return [[m[1][1] / d, -m[0][1] / d],
            [-m[1][0] / d, m[0][0] / d]]


def _inv3(m):
    # Cofactor expansion: inverse = adjugate / determinant.
    def minor(i, j):
        rows = [r for r in range(3) if r != i]
        cols = [c for c in range(3) if c != j]
        return m[rows[0]][cols[0]] * m[rows[1]][cols[1]] - m[rows[0]][cols[1]] * m[rows[1]][cols[0]]
    det = sum(((-1) ** j) * m[0][j] * minor(0, j) for j in range(3))
    return [[((-1) ** (i + j)) * minor(j, i) / det for j in range(3)] for i in range(3)]


def expected(p):
    # The inverse of a matrix is defined by A @ A^{-1} = I; for 2x2 and 3x3 matrices
    # the adjugate/determinant formula gives it exactly, independent of any library.
    a = p["a"]
    n = len(a)
    if n == 2:
        return _inv2(a)
    return _inv3(a)


def observed(p):
    import numpy as np
    from scipy.linalg import inv
    a = np.array(p["a"], dtype=complex)
    return inv(a).tolist()


def same(a, b):
    # Compare elementwise with a relative tolerance; the wrong 1.17.0 values differ by
    # orders of magnitude, so 1e-6 is plenty to separate right from wrong.
    for ra, rb in zip(a, b):
        for x, y in zip(ra, rb):
            if abs(x - y) > 1e-6 * max(1.0, abs(y)):
                return False
    return True
