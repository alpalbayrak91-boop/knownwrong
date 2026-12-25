"""Rotation.from_matrix fails to return the nearest rotation unless orthonormal or symmetric positive-definite."""
import math


def cases():
    return [
        ("docs example, 0.5 * Rz(90)", True, {"m": [[0.0, -0.5, 0.0], [0.5, 0.0, 0.0], [0.0, 0.0, 0.5]]}),
        ("2 * Rz(90)", True, {"m": [[0.0, -2.0, 0.0], [2.0, 0.0, 0.0], [0.0, 0.0, 2.0]]}),
        ("sheared matrix", True, {"m": [[1.0, 0.5, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]}),
        ("1.001 * Rz(90)", True, {"m": [[0.0, -1.001, 0.0], [1.001, 0.0, 0.0], [0.0, 0.0, 1.001]]}),
        ("diag(1, 2, 3) @ Rz(90)", True, {"m": [[0.0, -1.0, 0.0], [2.0, 0.0, 0.0], [0.0, 0.0, 3.0]]}),
        ("tilted symmetric indefinite, det > 0", True, {"m": [[0.0, 0.5, 0.0], [0.5, 0.0, 0.0], [0.0, 0.0, -0.5]]}),
        ("positive scalar multiple of identity", False, {"m": [[2.0, 0.0, 0.0], [0.0, 2.0, 0.0], [0.0, 0.0, 2.0]]}),
        ("positive diagonal scaling", False, {"m": [[1.0, 0.0, 0.0], [0.0, 2.0, 0.0], [0.0, 0.0, 3.0]]}),
        ("tilted symmetric positive-definite", False, {"m": [[2.0, 0.5, 0.0], [0.5, 3.0, 0.0], [0.0, 0.0, 1.5]]}),
        ("exact rotation", False, {"m": [[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]]}),
        ("near-orthonormal, tiny roundoff", False, {"m": [[1.0, 1e-12, 0.0], [-1e-12, 1.0, 0.0], [0.0, 0.0, 1.0]]}),
    ]


def same(a, b):
    return len(a) == len(b) and all(
        math.isclose(x, y, rel_tol=1e-8, abs_tol=1e-11) for x, y in zip(a, b)
    )


def _det3(m):
    return (m[0][0] * (m[1][1] * m[2][2] - m[1][2] * m[2][1])
            - m[0][1] * (m[1][0] * m[2][2] - m[1][2] * m[2][0])
            + m[0][2] * (m[1][0] * m[2][1] - m[1][1] * m[2][0]))


def _matmul(a, b):
    return [[sum(a[i][k] * b[k][j] for k in range(3)) for j in range(3)] for i in range(3)]


def _transpose(a):
    return [[a[j][i] for j in range(3)] for i in range(3)]


def _jacobi_eig_sym(a):
    a = [row[:] for row in a]
    v = [[1.0 if i == j else 0.0 for j in range(3)] for i in range(3)]
    for _ in range(100):
        off = sum(a[i][j] ** 2 for i in range(3) for j in range(3) if i != j)
        if off < 1e-30:
            break
        for p in range(3):
            for q in range(p + 1, 3):
                if abs(a[p][q]) < 1e-300:
                    continue
                theta = (a[q][q] - a[p][p]) / (2.0 * a[p][q])
                t = (1.0 if theta >= 0 else -1.0) / (abs(theta) + math.sqrt(theta * theta + 1.0))
                c = 1.0 / math.sqrt(t * t + 1.0)
                s = t * c
                for k in range(3):
                    akp, akq = a[k][p], a[k][q]
                    a[k][p] = c * akp - s * akq
                    a[k][q] = s * akp + c * akq
                for k in range(3):
                    apk, aqk = a[p][k], a[q][k]
                    a[p][k] = c * apk - s * aqk
                    a[q][k] = s * apk + c * aqk
                for k in range(3):
                    vkp, vkq = v[k][p], v[k][q]
                    v[k][p] = c * vkp - s * vkq
                    v[k][q] = s * vkp + c * vkq
    return [a[i][i] for i in range(3)], v


def expected(p):
    m = p["m"]
    mtm = _matmul(_transpose(m), m)
    vals, vecs = _jacobi_eig_sym(mtm)
    inv_sqrt = [[0.0] * 3 for _ in range(3)]
    for i in range(3):
        for j in range(3):
            inv_sqrt[i][j] = sum(vecs[i][k] * vecs[j][k] / math.sqrt(vals[k]) for k in range(3))
    r = _matmul(m, inv_sqrt)
    if _det3(r) < 0:
        k = min(range(3), key=lambda i: vals[i])
        u = [vecs[i][k] for i in range(3)]
        r = [[r[i][j] - 2.0 * u[i] * sum(u[l] * r[l][j] for l in range(3)) for j in range(3)]
             for i in range(3)]
    return [r[i][j] for i in range(3) for j in range(3)]


def observed(p):
    from scipy.spatial.transform import Rotation
    return [float(x) for x in Rotation.from_matrix(p["m"]).as_matrix().ravel()]
