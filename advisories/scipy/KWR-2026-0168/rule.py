import math
import random


def _matmul(a, b):
    return [[sum(a[i][k] * b[k][j] for k in range(3)) for j in range(3)] for i in range(3)]


def _transpose(a):
    return [[a[j][i] for j in range(3)] for i in range(3)]


def _det3(m):
    return (
        m[0][0] * (m[1][1] * m[2][2] - m[1][2] * m[2][1])
        - m[0][1] * (m[1][0] * m[2][2] - m[1][2] * m[2][0])
        + m[0][2] * (m[1][0] * m[2][1] - m[1][1] * m[2][0])
    )


def _symmetrize(m):
    return [[0.5 * (m[i][j] + m[j][i]) if i != j else m[i][i] for j in range(3)] for i in range(3)]


def _rot_axis_angle(ax, ay, az, angle):
    n = math.sqrt(ax * ax + ay * ay + az * az)
    ux, uy, uz = ax / n, ay / n, az / n
    c, s = math.cos(angle), math.sin(angle)
    t = 1.0 - c
    return [
        [t * ux * ux + c, t * ux * uy - s * uz, t * ux * uz + s * uy],
        [t * ux * uy + s * uz, t * uy * uy + c, t * uy * uz - s * ux],
        [t * ux * uz - s * uy, t * uy * uz + s * ux, t * uz * uz + c],
    ]


def sample(rng: random.Random):
    mode = rng.randrange(7)
    ax = rng.uniform(-1.0, 1.0) or 0.3
    ay = rng.uniform(-1.0, 1.0) or -0.4
    az = rng.uniform(-1.0, 1.0) or 0.5
    ang = rng.uniform(0.05, math.pi - 0.05)
    q = _rot_axis_angle(ax, ay, az, ang)

    if mode == 0:
        if rng.random() < 0.3:
            q = _rot_axis_angle(ax, ay, az, math.pi)
        return {"m": q}
    if mode == 1:
        d = [rng.uniform(0.2, 5.0), rng.uniform(0.2, 5.0), rng.uniform(0.2, 5.0)]
        diag = [[d[i] if i == j else 0.0 for j in range(3)] for i in range(3)]
        return {"m": _symmetrize(_matmul(_matmul(q, diag), _transpose(q)))}
    if mode == 2:
        l1 = -rng.uniform(0.2, 4.0)
        l2 = -rng.uniform(0.2, 4.0)
        l3 = rng.uniform(0.3, 5.0)
        diag = [[(l1, l2, l3)[i] if i == j else 0.0 for j in range(3)] for i in range(3)]
        return {"m": _symmetrize(_matmul(_matmul(q, diag), _transpose(q)))}
    if mode == 3:
        eps = rng.choice([1e-13, 1e-12, 1e-11, 1e-6, 1e-5, 1e-4, 1e-3])
        return {"m": [[q[i][j] + eps * rng.uniform(-1.0, 1.0) for j in range(3)] for i in range(3)]}
    if mode == 4:
        c = 10.0 ** rng.uniform(-2.5, 2.5)
        if abs(c - 1.0) < 0.05:
            c = 2.5
        return {"m": [[c * x for x in row] for row in q]}
    if mode == 5:
        s = [rng.uniform(0.3, 4.0), rng.uniform(0.3, 4.0), rng.uniform(0.3, 4.0)]
        sh = [
            [s[0], rng.uniform(-1.5, 1.5), rng.uniform(-1.0, 1.0)],
            [0.0, s[1], rng.uniform(-1.5, 1.5)],
            [0.0, 0.0, s[2]],
        ]
        return {"m": _matmul(sh, q)}
    while True:
        m = [[rng.uniform(-3.0, 3.0) for _ in range(3)] for _ in range(3)]
        d = _det3(m)
        if abs(d) > 0.15:
            if d < 0:
                m[0] = [-x for x in m[0]]
            return {"m": m}


def applies(p):
    m = p["m"]
    mmt = _matmul(m, _transpose(m))
    ortho_err = max(abs(mmt[i][j] - (1.0 if i == j else 0.0)) for i in range(3) for j in range(3))
    if ortho_err <= 1e-9:
        return False
    asym_err = max(abs(m[i][j] - m[j][i]) for i in range(3) for j in range(3))
    if asym_err <= 1e-9:
        det2 = m[0][0] * m[1][1] - m[0][1] * m[1][0]
        if m[0][0] > 0.0 and det2 > 0.0 and _det3(m) > 0.0:
            return False
    return True


def workaround(p):
    import numpy as np
    from scipy.spatial.transform import Rotation

    arr = np.asarray(p["m"], dtype=float)
    u, _, vt = np.linalg.svd(arr)
    sign = np.where(np.linalg.det(u @ vt) < 0.0, -1.0, 1.0)
    u[..., -1] *= sign[..., None]
    return [float(x) for x in Rotation.from_matrix(u @ vt).as_matrix().ravel()]
