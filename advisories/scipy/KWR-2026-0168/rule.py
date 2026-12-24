import math
import random


def _rot_matrix(rng: random.Random):
    axis = rng.choice(["x", "y", "z"])
    angle = rng.choice([0.3, 0.7, math.pi / 4, math.pi / 3, math.pi / 2, 1.9, 2.3])
    if rng.random() < 0.5:
        angle = -angle
    c, s = math.cos(angle), math.sin(angle)
    if axis == "z":
        return [[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]]
    if axis == "y":
        return [[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]]
    return [[1.0, 0.0, 0.0], [0.0, c, -s], [0.0, s, c]]


def _is_diag(m):
    return all(abs(m[i][j]) <= 1e-12 for i in range(3) for j in range(3) if i != j)


def _ortho_err(m):
    err = 0.0
    for i in range(3):
        for j in range(3):
            dot = sum(m[i][k] * m[j][k] for k in range(3))
            target = 1.0 if i == j else 0.0
            err = max(err, abs(dot - target))
    return err


def _make_one(rng: random.Random):
    kind = rng.choice(["exact_rot", "scaled_rot", "aniso_rot", "shear", "diag_scaled", "near_ortho"])
    if kind == "exact_rot":
        return _rot_matrix(rng)
    if kind == "scaled_rot":
        r = _rot_matrix(rng)
        s = rng.choice([0.1, 0.5, 0.8, 1.2, 2.0, 5.0])
        return [[s * x for x in row] for row in r]
    if kind == "aniso_rot":
        r = _rot_matrix(rng)
        scales = [rng.choice([0.5, 0.8, 1.5, 2.0, 3.0]) for _ in range(3)]
        return [[scales[i] * r[i][j] for j in range(3)] for i in range(3)]
    if kind == "shear":
        m = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]
        i, j = rng.sample([0, 1, 2], 2)
        m[i][j] = rng.choice([-1.0, -0.5, 0.25, 0.5, 1.0])
        return m
    if kind == "diag_scaled":
        return [[rng.choice([0.5, 1.0, 2.0, 3.0]) if i == j else 0.0 for j in range(3)] for i in range(3)]
    eps = rng.choice([1e-12, 1e-11])
    return [[1.0, eps, 0.0], [-eps, 1.0, 0.0], [0.0, 0.0, 1.0]]


def sample(rng: random.Random):
    dtype = rng.choice(["float64", "float64", "float32"])
    if rng.random() < 0.25:
        return {"m": [_make_one(rng), _make_one(rng)], "batch": True, "dtype": dtype}
    return {"m": _make_one(rng), "dtype": dtype}


def applies(p):
    mats = p["m"] if p.get("batch") else [p["m"]]
    return any(_ortho_err(m) > 1e-4 and not _is_diag(m) for m in mats)


def workaround(p):
    import numpy as np
    from scipy.spatial.transform import Rotation

    dtype = np.float32 if p.get("dtype") == "float32" else np.float64
    arr = np.array(p["m"], dtype=dtype).astype(float)
    if arr.ndim == 2:
        mats = arr[np.newaxis, :, :]
        single = True
    else:
        mats = arr
        single = False
    out = np.empty_like(mats)
    for idx, m in enumerate(mats):
        u, _, vt = np.linalg.svd(m)
        if np.linalg.det(u @ vt) < 0:
            u[:, -1] *= -1
        out[idx] = u @ vt
    r = Rotation.from_matrix(out[0] if single else out)
    return [float(x) for x in r.as_matrix().ravel()]
