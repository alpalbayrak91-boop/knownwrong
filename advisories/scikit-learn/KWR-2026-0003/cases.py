"""randomized_svd and randomized_range_finder silently return wrong results for complex matrices."""
import math


def cases():
    return [
        ("complex128 4x2 randomized_svd", True, {
            "fn": "randomized_svd",
            "rows": [[1 + 1j, 2 + 0j], [0 + 1j, 1 - 1j], [2 + 0j, 0 + 2j], [1 - 1j, 1 + 1j]],
            "n_components": 2, "dtype": "complex128", "n_iter": 4, "normalizer": "auto",
            "transpose": "auto", "sparse": False, "random_state": 0,
        }),
        ("complex64 5x4 randomized_svd (4 columns)", True, {
            "fn": "randomized_svd",
            "rows": [
                [1 + 2j, 3 - 1j, 0 + 1j, 2 + 1j],
                [2 - 1j, 1 + 1j, 1 - 2j, 0 + 2j],
                [0 + 3j, 2 + 2j, 3 + 0j, 1 - 1j],
                [1 + 0j, 0 - 2j, 2 + 1j, 3 + 2j],
                [2 + 1j, 1 - 1j, 1 + 2j, 0 - 1j],
            ],
            "n_components": 3, "dtype": "complex64", "n_iter": 3, "normalizer": "QR",
            "transpose": False, "sparse": False, "random_state": 7,
        }),
        ("complex128 sparse 5x3 randomized_svd", True, {
            "fn": "randomized_svd",
            "rows": [[1 + 1j, 0 + 2j, 1 - 1j], [2 + 0j, 1 + 1j, 0 + 1j], [0 + 1j, 2 - 2j, 1 + 0j],
                     [1 - 1j, 1 + 0j, 2 + 1j], [3 + 1j, 0 - 1j, 1 + 2j]],
            "n_components": 3, "dtype": "complex128", "n_iter": 3, "normalizer": "LU",
            "transpose": "auto", "sparse": True, "random_state": 42,
        }),
        ("complex128 4x3 randomized_range_finder destroys dominant subspace", True, {
            "fn": "randomized_range_finder",
            "rows": [
                [20 + 0j, 0 + 0j, 0 + 0j],
                [0 + 20j, 0 + 0j, 0 + 0j],
                [0 + 0j, 1 + 0j, 0 + 0j],
                [0 + 0j, 0 + 0j, 0.5 + 0j],
            ],
            "n_components": 1, "dtype": "complex128", "n_iter": 6, "normalizer": "QR",
            "sparse": False, "random_state": 0,
        }),
        ("real float64 5x4 randomized_svd", False, {
            "fn": "randomized_svd",
            "rows": [[1.0, 2.0, 0.0, 1.0], [0.0, 1.0, 2.0, -1.0], [2.0, 0.0, 1.0, 3.0],
                     [1.0, 1.0, -1.0, 2.0], [3.0, -1.0, 2.0, 0.0]],
            "n_components": 3, "dtype": "float64", "n_iter": 4, "normalizer": "auto",
            "transpose": "auto", "sparse": False, "random_state": 0,
        }),
        ("real float32 3x2 QR randomized_svd", False, {
            "fn": "randomized_svd",
            "rows": [[1.0, 3.0], [2.0, 1.0], [0.0, 2.0]],
            "n_components": 2, "dtype": "float32", "n_iter": 2, "normalizer": "QR",
            "transpose": False, "sparse": False, "random_state": 7,
        }),
        ("real float64 4x3 randomized_range_finder", False, {
            "fn": "randomized_range_finder",
            "rows": [
                [20.0, 0.0, 0.0],
                [0.0, 20.0, 0.0],
                [0.0, 0.0, 0.5],
                [0.0, 0.0, 0.0],
            ],
            "n_components": 2, "dtype": "float64", "n_iter": 6, "normalizer": "QR",
            "sparse": False, "random_state": 0,
        }),
        ("real sparse 5x3 randomized_svd", False, {
            "fn": "randomized_svd",
            "rows": [[1.0, 0.0, 1.0], [2.0, 1.0, 0.0], [0.0, 2.0, 1.0], [1.0, 1.0, 2.0], [3.0, 0.0, 1.0]],
            "n_components": 3, "dtype": "float64", "n_iter": 3, "normalizer": "LU",
            "transpose": "auto", "sparse": True, "random_state": 42,
        }),
    ]


def same(a, b):
    if not isinstance(a, list) or not isinstance(b, list) or len(a) != len(b):
        return False
    return all(math.isclose(x, y, rel_tol=1e-4, abs_tol=1e-4) for x, y in zip(a, b))


def observed(p):
    import numpy as np
    from scipy import sparse
    from sklearn.utils.extmath import randomized_range_finder, randomized_svd

    dtype_map = {
        "complex128": np.complex128,
        "complex64": np.complex64,
        "float64": np.float64,
        "float32": np.float32,
    }
    default_dt = "complex128" if any(isinstance(v, complex) for row in p["rows"] for v in row) else "float64"
    dtype = dtype_map[p.get("dtype", default_dt)]
    X_dense = np.array(p["rows"], dtype=dtype)
    X = sparse.csr_matrix(X_dense) if p.get("sparse", False) else X_dense

    if p.get("fn", "randomized_svd") == "randomized_range_finder":
        n_iter = p.get("n_iter", 6)
        if n_iter == "auto":
            n_iter = 6
        Q = randomized_range_finder(
            X,
            size=p["n_components"],
            n_iter=n_iter,
            power_iteration_normalizer=p.get("normalizer", "auto"),
            random_state=p.get("random_state", 0),
        )
        proj = Q @ (Q.conj().T @ X_dense)
        return [float(np.linalg.norm(X_dense - proj))]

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


def _hermitian_singular_values(rows):
    m = len(rows)
    n = len(rows[0])
    A = [[complex(v) for v in row] for row in rows]
    N = 2 * n
    S = [[0.0] * N for _ in range(N)]
    for i in range(n):
        for j in range(n):
            g = sum(A[k][i].conjugate() * A[k][j] for k in range(m))
            re, im = g.real, g.imag
            S[i][j] = re
            S[i + n][j + n] = re
            S[i][j + n] = -im
            S[i + n][j] = im

    for _ in range(40):
        max_off = 0.0
        for p_idx in range(N):
            for q_idx in range(p_idx + 1, N):
                apq = abs(S[p_idx][q_idx])
                if apq > max_off:
                    max_off = apq
        if max_off < 1e-13:
            break
        for p_idx in range(N):
            for q_idx in range(p_idx + 1, N):
                apq = S[p_idx][q_idx]
                if abs(apq) < 1e-15:
                    continue
                tau = (S[q_idx][q_idx] - S[p_idx][p_idx]) / (2.0 * apq)
                t = (1.0 / (tau + math.sqrt(1.0 + tau * tau))) if tau >= 0.0 else (-1.0 / (-tau + math.sqrt(1.0 + tau * tau)))
                c = 1.0 / math.sqrt(1.0 + t * t)
                s = t * c
                app, aqq = S[p_idx][p_idx], S[q_idx][q_idx]
                S[p_idx][p_idx] = app - t * apq
                S[q_idx][q_idx] = aqq + t * apq
                S[p_idx][q_idx] = 0.0
                S[q_idx][p_idx] = 0.0
                for r in range(N):
                    if r != p_idx and r != q_idx:
                        arp, arq = S[r][p_idx], S[r][q_idx]
                        S[r][p_idx] = S[p_idx][r] = c * arp - s * arq
                        S[r][q_idx] = S[q_idx][r] = s * arp + c * arq

    eigs2 = sorted((S[i][i] for i in range(N)), reverse=True)
    eigs = [0.5 * (eigs2[2 * k] + eigs2[2 * k + 1]) for k in range(n)]
    return [math.sqrt(max(e, 0.0)) for e in eigs]


def expected(p):
    sv = _hermitian_singular_values(p["rows"])
    k = p["n_components"]
    if p.get("fn", "randomized_svd") == "randomized_range_finder":
        tail_sq = sum(v * v for v in sv[k:])
        return [math.sqrt(max(tail_sq, 0.0))]
    return sv[:k]
