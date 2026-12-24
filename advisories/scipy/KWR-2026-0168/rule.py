import math
import random


def _matmul(a, b):
    return [[sum(a[i][k] * b[k][j] for k in range(3)) for j in range(3)] for i in range(3)]


def _rot(axis, deg):
    t = math.radians(deg)
    c, s = math.cos(t), math.sin(t)
    if axis == "z":
        return [[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]]
    if axis == "x":
        return [[1.0, 0.0, 0.0], [0.0, c, -s], [0.0, s, c]]
    return [[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]]


def sample(rng: random.Random):
    kind = rng.choice(["scaled_rot", "shear", "diag_rot", "symmetric", "exact_rot", "roundoff"])
    if kind == "exact_rot":
        axis = rng.choice(["x", "y", "z"])
        deg = rng.choice([0.0, 30.0, 45.0, 90.0, 120.0, 180.0])
        m = _rot(axis, deg)
    elif kind == "roundoff":
        eps = rng.choice([1e-12, 1e-10])
        m = [[1.0, eps, 0.0], [-eps, 1.0, 0.0], [0.0, 0.0, 1.0]]
    elif kind == "symmetric":
        a, b, c = rng.choice([(2.0, 2.0, 2.0), (0.5, 0.5, 0.5), (1.0, 2.0, 3.0), (-1.5, -1.5, 1.5)])
        m = [[a, 0.0, 0.0], [0.0, b, 0.0], [0.0, 0.0, c]]
    elif kind == "scaled_rot":
        s = rng.choice([0.5, 0.8, 1.0, 1.001, 1.5, 2.0])
        axis = rng.choice(["x", "y", "z"])
        deg = rng.choice([30.0, 45.0, 90.0, 120.0, 180.0])
        r = _rot(axis, deg)
        m = [[s * x for x in row] for row in r]
    elif kind == "shear":
        sh = rng.choice([0.0, 1e-3, 0.1, 0.5])
        m = [[1.0, sh, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]
    else:
        diag = rng.choice([(1.0, 2.0, 3.0), (2.0, 1.0, 0.5), (1.0, 1.0, 2.0)])
        axis = rng.choice(["x", "y", "z"])
        deg = rng.choice([0.0, 45.0, 90.0, 120.0])
        d = [[diag[0], 0.0, 0.0], [0.0, diag[1], 0.0], [0.0, 0.0, diag[2]]]
        m = _matmul(d, _rot(axis, deg))
    return {"m": m}


def applies(p):
    m = p["m"]
    mt = [[m[j][i] for j in range(3)] for i in range(3)]
    mmt = _matmul(m, mt)
    ortho_err = max(abs(mmt[i][j] - (1.0 if i == j else 0.0)) for i in range(3) for j in range(3))
    asym_err = max(abs(m[i][j] - m[j][i]) for i in range(3) for j in range(3))
    return ortho_err > 1e-6 and asym_err > 1e-6


def workaround(p):
    import numpy as np
    from scipy.spatial.transform import Rotation

    u, _, vt = np.linalg.svd(np.asarray(p["m"], dtype=float))
    if np.linalg.det(u @ vt) < 0:
        u[:, -1] = -u[:, -1]
    return [float(x) for x in Rotation.from_matrix(u @ vt).as_matrix().ravel()]
