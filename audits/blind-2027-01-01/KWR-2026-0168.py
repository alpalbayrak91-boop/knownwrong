def _det3(m):
    return (
        m[0][0] * (m[1][1] * m[2][2] - m[1][2] * m[2][1])
        - m[0][1] * (m[1][0] * m[2][2] - m[1][2] * m[2][0])
        + m[0][2] * (m[1][0] * m[2][1] - m[1][1] * m[2][0])
    )


def _applies_single(m):
    det = _det3(m)
    if det <= 0.0:
        return False
    max_ortho = max(
        abs(sum(m[i][k] * m[j][k] for k in range(3)) - (1.0 if i == j else 0.0))
        for i in range(3)
        for j in range(3)
    )
    if max_ortho <= 1e-9:
        return False
    max_sym = max(abs(m[i][j] - m[j][i]) for i in range(3) for j in range(3))
    is_spd = (
        max_sym <= 1e-9
        and m[0][0] > 0.0
        and (m[0][0] * m[1][1] - m[0][1] * m[1][0]) > 0.0
        and det > 0.0
    )
    return not is_spd


def applies(p):
    m = p['m']
    if isinstance(m[0][0], (list, tuple)):
        return any(_applies_single(mat) for mat in m)
    return _applies_single(m)


def workaround(p):
    import numpy as np
    from scipy.spatial.transform import Rotation

    m = np.asarray(p['m'], dtype=float)
    u, _, vt = np.linalg.svd(m)
    det = np.linalg.det(u @ vt)
    u[..., -1] *= np.where(det < 0, -1.0, 1.0)[..., None]
    return [float(x) for x in Rotation.from_matrix(u @ vt).as_matrix().ravel()]
