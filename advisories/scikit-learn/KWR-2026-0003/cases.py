"""randomized_svd silently returns wrong singular values for complex matrices."""
import math


def cases():
    return [
        ("complex128 4x2", True, {
            "rows": [[1 + 1j, 2 + 0j], [0 + 1j, 1 - 1j], [2 + 0j, 0 + 2j], [1 - 1j, 1 + 1j]],
            "n_components": 2, "dtype": "complex128", "n_iter": 4, "normalizer": "auto",
            "transpose": "auto", "sparse": False, "random_state": 0,
        }),
        ("complex128 3x2 QR", True, {
            "rows": [[1 + 2j, 3 - 1j], [2 - 1j, 1 + 1j], [0 + 3j, 2 + 2j]],
            "n_components": 2, "dtype": "complex128", "n_iter": 2, "normalizer": "QR",
            "transpose": False, "sparse": False, "random_state": 7,
        }),
        ("complex128 sparse 5x3", True, {
            "rows": [[1 + 1j, 0 + 2j, 1 - 1j], [2 + 0j, 1 + 1j, 0 + 1j], [0 + 1j, 2 - 2j, 1 + 0j], [1 - 1j, 1 + 0j, 2 + 1j], [3 + 1j, 0 - 1j, 1 + 2j]],
            "n_components": 3, "dtype": "complex128", "n_iter": 3, "normalizer": "LU",
            "transpose": "auto", "sparse": True, "random_state": 42,
        }),
        ("real float64 4x2", False, {
            "rows": [[1.0, 2.0], [0.0, 1.0], [2.0, 0.0], [1.0, 1.0]],
            "n_components": 2, "dtype": "float64", "n_iter": 4, "normalizer": "auto",
            "transpose": "auto", "sparse": False, "random_state": 0,
        }),
        ("real float64 3x2 QR", False, {
            "rows": [[1.0, 3.0], [2.0, 1.0], [0.0, 2.0]],
            "n_components": 2, "dtype": "float64", "n_iter": 2, "normalizer": "QR",
            "transpose": False, "sparse": False, "random_state": 7,
        }),
        ("real sparse 5x3", False, {
            "rows": [[1.0, 0.0, 1.0], [2.0, 1.0, 0.0], [0.0, 2.0, 1.0], [1.0, 1.0, 2.0], [3.0, 0.0, 1.0]],
            "n_components": 3, "dtype": "float64", "n_iter": 3, "normalizer": "LU",
            "transpose": "auto", "sparse": True, "random_state": 42,
        }),
    ]


def observed(p):
    import numpy as np
    from scipy import sparse
    from sklearn.utils.extmath import randomized_svd

    dtype_map = {
        "complex128": np.complex128,
        "float64": np.float64,
    }
    dtype = dtype_map[p.get("dtype", "complex128" if any(isinstance(v, complex) for row in p["rows"] for v in row) else "float64")]
    X = np.array(p["rows"], dtype=dtype)
    if p.get("sparse", False):
        X = sparse.csr_matrix(X)
    _, s, _ = randomized_svd(
        X,
        n_components=p["n_components"],
        n_oversamples=p.get("n_oversamples", 10),
        n_iter=p.get("n_iter", "auto"),
        power_iteration_normalizer=p.get("normalizer", "auto"),
        transpose=p.get("transpose", "auto"),
        random_state=p.get("random_state", 0),
    )
    return [float(v) for v in s]


def expected(p):
    rows = p["rows"]
    m = len(rows)
    n = len(rows[0])
    A = [[complex(v) for v in row] for row in rows]
    G = [[sum(A[k][i].conjugate() * A[k][j] for k in range(m))
          for j in range(n)] for i in range(n)]
    if n == 1:
        eigs = [G[0][0].real]
    elif n == 2:
        tr = (G[0][0] + G[1][1]).real
        det = (G[0][0] * G[1][1] - G[0][1] * G[1][0]).real
        disc = max(tr * tr - 4.0 * det, 0.0)
        eigs = [(tr + math.sqrt(disc)) / 2.0, (tr - math.sqrt(disc)) / 2.0]
    else:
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
