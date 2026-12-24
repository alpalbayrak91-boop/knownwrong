"""Rotation.from_matrix does not return the nearest proper rotation for non-orthogonal inputs."""
import math
import struct


def cases():
    return [
        ("docs example, 0.5 * Rz(90)", True, {"m": [[0.0, -0.5, 0.0], [0.5, 0.0, 0.0], [0.0, 0.0, 0.5]]}),
        ("2 * Rz(90)", True, {"m": [[0.0, -2.0, 0.0], [2.0, 0.0, 0.0], [0.0, 0.0, 2.0]]}),
        ("sheared matrix", True, {"m": [[1.0, 0.5, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]}),
        ("batched [0.5 * Rz(90), I]", True, {
            "m": [[[0.0, -0.5, 0.0], [0.5, 0.0, 0.0], [0.0, 0.0, 0.5]],
                  [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]],
            "batch": True,
        }),
        ("positive scalar multiple of identity", False, {"m": [[2.0, 0.0, 0.0], [0.0, 2.0, 0.0], [0.0, 0.0, 2.0]]}),
        ("exact rotation", False, {"m": [[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]]}),
        ("near-orthonormal, tiny roundoff", False, {"m": [[1.0, 1e-12, 0.0], [-1e-12, 1.0, 0.0], [0.0, 0.0, 1.0]]}),
    ]


def _f32(x):
    return struct.unpack("f", struct.pack("f", x))[0]


def _det3(m):
    return (m[0][0] * (m[1][1] * m[2][2] - m[1][2] * m[2][1])
            - m[0][1] * (m[1][0] * m[2][2] - m[1][2] * m[2][0])
            + m[0][2] * (m[1][0] * m[2][1] - m[1][1] * m[2][0]))


def _matmul(a, b):
    return [[sum(a[i][k] * b[k][j] for k in range(3)) for j in range(3)] for i in range(3)]


def _transpose(a):
    return [[a[j][i] for j in range(3)] for i in range(3)]


def _jacobi_eig_sym(a):
    """Eigen-decomposition of a symmetric 3x3 matrix by cyclic Jacobi rotations."""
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


def _procrustes(m):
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


def expected(p):
    # Orthogonal Procrustes solution R = M (M^T M)^(-1/2), matching float32 rounding
    # when dtype='float32' because Rotation.from_matrix casts the array to float64.
    mats = p["m"] if p.get("batch") else [p["m"]]
    if p.get("dtype") == "float32":
        mats = [[[_f32(x) for x in row] for row in m] for m in mats]
    out = []
    for m in mats:
        out.extend(_procrustes(m))
    return out


def same(a, b):
    # Entries of rotation matrices lie in [-1, 1]; near-zero entries (e.g. 1e-16 vs 0.0)
    # require abs_tol=1e-9 alongside rel_tol=1e-7 to absorb SVD/Jacobi rounding noise.
    if len(a) != len(b):
        return False
    return all(math.isclose(x, y, rel_tol=1e-7, abs_tol=1e-9) for x, y in zip(a, b))


def observed(p):
    import numpy as np
    from scipy.spatial.transform import Rotation
    dtype = np.float32 if p.get("dtype") == "float32" else np.float64
    arr = np.array(p["m"], dtype=dtype)
    return [float(x) for x in Rotation.from_matrix(arr).as_matrix().ravel()]
