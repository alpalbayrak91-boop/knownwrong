"""pinvh can reciprocate a spurious nonzero eigenvalue of a singular matrix."""
import math
from fractions import Fraction


def cases():
    laplacian = [[1, -1, 0], [-1, 2, -1], [0, -1, 1]]

    def scaled(c):
        return [[c * x for x in row] for row in laplacian]

    return [
        ("path Laplacian, default cutoff", True, {"A": scaled(1)}),
        ("path Laplacian times 4", True, {"A": scaled(4)}),
        ("path Laplacian times one quarter", True, {"A": scaled(0.25)}),
        ("explicit relative cutoff excludes the zero eigenvalue", False,
         {"A": scaled(1), "rtol": 1e-12}),
        ("explicit absolute cutoff excludes the zero eigenvalue", False,
         {"A": scaled(4), "atol": 1e-12}),
        ("nonsingular shift of the same matrix", False,
         {"A": [[2, -1, 0], [-1, 3, -1], [0, -1, 2]]}),
        ("diagonal matrix with an exact zero eigenvalue", False,
         {"A": [[3, 0, 0], [0, 1, 0], [0, 0, 0]]}),
    ]


def observed(p):
    from scipy.linalg import pinvh
    result = pinvh(p["A"], atol=p.get("atol"), rtol=p.get("rtol"))
    return result.tolist()


def expected(p):
    # For real symmetric A, let B be a matrix whose columns span range(A).
    # A is invertible when restricted to that subspace, and the Moore-Penrose
    # pseudoinverse is A+ = B (B^T A B)^-1 B^T, with A+ equal to zero on ker(A).
    # Exact rational arithmetic therefore gives the pseudoinverse without an
    # eigensolver or a numerical library.
    A = [[Fraction(x) for x in row] for row in p["A"]]
    n = len(A)

    # Construct an orthogonal basis of range(A) from its columns.
    basis = []
    for j in range(n):
        v = [A[i][j] for i in range(n)]
        for b in basis:
            coefficient = sum(v[i] * b[i] for i in range(n)) / sum(
                x * x for x in b
            )
            v = [v[i] - coefficient * b[i] for i in range(n)]
        if any(v):
            basis.append(v)

    rank = len(basis)

    def solve(M, rhs):
        # Gauss-Jordan elimination; M is invertible by the range construction.
        size = len(M)
        aug = [M[i][:] + [rhs[i]] for i in range(size)]
        for col in range(size):
            pivot_row = next(
                row for row in range(col, size) if aug[row][col] != 0
            )
            aug[col], aug[pivot_row] = aug[pivot_row], aug[col]
            pivot = aug[col][col]
            aug[col] = [x / pivot for x in aug[col]]
            for row in range(size):
                if row != col and aug[row][col] != 0:
                    factor = aug[row][col]
                    aug[row] = [
                        aug[row][k] - factor * aug[col][k]
                        for k in range(size + 1)
                    ]
        return [aug[i][-1] for i in range(size)]

    # Ab[l] is A times basis vector l, and G = B^T A B.
    Ab = [
        [sum(A[i][j] * b[j] for j in range(n)) for i in range(n)]
        for b in basis
    ]
    G = [
        [sum(basis[k][i] * Ab[l][i] for i in range(n))
         for l in range(rank)]
        for k in range(rank)
    ]

    # Column j of A+ is B G^-1 B^T e_j.
    columns = []
    for j in range(n):
        coefficients = solve(G, [b[j] for b in basis])
        columns.append([
            sum(coefficients[k] * basis[k][i] for k in range(rank))
            for i in range(n)
        ])

    return [
        [float(columns[j][i]) for j in range(n)]
        for i in range(n)
    ]


def same(a, b):
    # Permit roundoff in entries whose exact value is zero, without tolerating
    # the enormous spurious-nullspace component produced by the affected code.
    if isinstance(a, list):
        return len(a) == len(b) and all(same(x, y) for x, y in zip(a, b))
    return math.isclose(a, b, rel_tol=1e-8, abs_tol=1e-10)
