"""randomized_svd can silently return wrong singular values for complex matrices."""
import math


def cases():
    # Each trigger requests all n singular values with random_state=0. The near
    # misses replace each complex matrix by its real part, changing only the dtype
    # and imaginary components. Diagonal and global-phase counterexamples cannot be
    # near misses: fixed releases reject them, although affected releases may succeed.
    return [
        ("complex 4x2", True, {"rows": [[1 + 1j, 2 + 0j], [0 + 1j, 1 - 1j], [2 + 0j, 0 + 2j], [1 - 1j, 1 + 1j]], "n_components": 2}),
        ("complex 3x2", True, {"rows": [[1 + 2j, 3 - 1j], [2 - 1j, 1 + 1j], [0 + 3j, 2 + 2j]], "n_components": 2}),
        ("complex 5x3", True, {"rows": [[1 + 1j, 0 + 2j, 1 - 1j], [2 + 0j, 1 + 1j, 0 + 1j], [0 + 1j, 2 - 2j, 1 + 0j], [1 - 1j, 1 + 0j, 2 + 1j], [3 + 1j, 0 - 1j, 1 + 2j]], "n_components": 3}),
        ("real 4x2", False, {"rows": [[1.0, 2.0], [0.0, 1.0], [2.0, 0.0], [1.0, 1.0]], "n_components": 2}),
        ("real 3x2", False, {"rows": [[1.0, 3.0], [2.0, 1.0], [0.0, 2.0]], "n_components": 2}),
        ("real 5x3", False, {"rows": [[1.0, 0.0, 1.0], [2.0, 1.0, 0.0], [0.0, 2.0, 1.0], [1.0, 1.0, 2.0], [3.0, 0.0, 1.0]], "n_components": 3}),
    ]


def observed(p):
    import numpy as np
    from sklearn.utils.extmath import randomized_svd

    is_complex = any(isinstance(v, complex) for row in p["rows"] for v in row)
    X = np.array(p["rows"], dtype=complex if is_complex else float)
    _, s, _ = randomized_svd(X, n_components=p["n_components"], random_state=0)
    return [float(v) for v in s]


def expected(p):
    # Singular values of A are the square roots of the eigenvalues of A^H A.
    # Build that tiny Hermitian matrix explicitly and use the quadratic formula
    # for n=2 or the trigonometric cubic solution for n=3.
    rows = p["rows"]
    m = len(rows)
    n = len(rows[0])
    A = [[complex(v) for v in row] for row in rows]
    G = [[sum(A[k][i].conjugate() * A[k][j] for k in range(m))
          for j in range(n)] for i in range(n)]
    if n == 2:
        tr = (G[0][0] + G[1][1]).real
        det = (G[0][0] * G[1][1] - G[0][1] * G[1][0]).real
        disc = max(tr * tr - 4 * det, 0.0)
        eigs = [(tr + math.sqrt(disc)) / 2, (tr - math.sqrt(disc)) / 2]
    else:
        # Characteristic polynomial: x^3 - c2*x^2 + c1*x - c0, where c1 is
        # the sum of the principal 2x2 minors and c0 is the determinant.
        c2 = (G[0][0] + G[1][1] + G[2][2]).real
        c1 = ((G[0][0] * G[1][1] - G[0][1] * G[1][0])
              + (G[0][0] * G[2][2] - G[0][2] * G[2][0])
              + (G[1][1] * G[2][2] - G[1][2] * G[2][1])).real
        c0 = (G[0][0] * (G[1][1] * G[2][2] - G[1][2] * G[2][1])
              - G[0][1] * (G[1][0] * G[2][2] - G[1][2] * G[2][0])
              + G[0][2] * (G[1][0] * G[2][1] - G[1][1] * G[2][0])).real
        a, b, c = -c2, c1, -c0
        depressed_p = b - a * a / 3.0
        depressed_q = 2.0 * a ** 3 / 27.0 - a * b / 3.0 + c
        r = math.sqrt(max(-depressed_p / 3.0, 0.0))
        cosine = -depressed_q / (2.0 * r ** 3) if r > 0 else 1.0
        phi = math.acos(max(-1.0, min(1.0, cosine)))
        eigs = [2.0 * r * math.cos((phi + 2.0 * math.pi * k) / 3.0) - a / 3.0
                for k in range(3)]
    eigs.sort(reverse=True)
    singular_values = [math.sqrt(max(e, 0.0)) for e in eigs]
    return singular_values[:p["n_components"]]
