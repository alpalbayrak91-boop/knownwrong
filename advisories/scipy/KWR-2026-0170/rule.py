import random


def _draw_2d(rng: random.Random, n: int, dt: str):
    is_cplx = dt.startswith("complex")
    zero_imag = is_cplx and rng.random() < 0.2
    mode = rng.choice(["dense", "upper_tri", "lower_tri", "iso_row", "iso_col", "block_diag_1_k", "block_diag_2_2"])

    a = [[0j if is_cplx else 0.0] * n for _ in range(n)]
    for i in range(n):
        d = rng.choice([3.0, 4.0, 5.0, 6.0])
        im_d = 0.0 if (not is_cplx or zero_imag) else rng.choice([-0.5, 0.0, 0.5])
        a[i][i] = complex(d, im_d) if is_cplx else d
        for j in range(n):
            if i != j:
                re = rng.choice([-0.5, -0.25, 0.25, 0.5])
                im = 0.0 if (not is_cplx or zero_imag) else rng.choice([-0.5, -0.25, 0.25, 0.5])
                a[i][j] = complex(re, im) if is_cplx else re

    z = 0j if is_cplx else 0.0
    if mode == "upper_tri":
        for i in range(1, n):
            for j in range(i):
                a[i][j] = z
    elif mode == "lower_tri":
        for i in range(n):
            for j in range(i + 1, n):
                a[i][j] = z
    elif mode == "iso_row" and n >= 2:
        r = rng.randrange(n)
        for j in range(n):
            if j != r:
                a[r][j] = z
    elif mode == "iso_col" and n >= 2:
        c = rng.randrange(n)
        for i in range(n):
            if i != c:
                a[i][c] = z
    elif mode == "block_diag_1_k" and n >= 3:
        k = rng.randrange(n)
        for j in range(n):
            if j != k:
                a[k][j] = z
                a[j][k] = z
    elif mode == "block_diag_2_2" and n == 4:
        for i in (0, 1):
            for j in (2, 3):
                a[i][j] = z
                a[j][i] = z
    return a


def sample(rng: random.Random):
    n = rng.choice([1, 2, 3, 4, 5])
    dt = rng.choice(["complex128", "complex64", "complex128", "float64", "float32"])
    disp = rng.choice([True, True, False])
    batched = n >= 2 and disp and rng.random() < 0.2
    if batched:
        m = [_draw_2d(rng, n, dt), _draw_2d(rng, n, dt)]
    else:
        m = _draw_2d(rng, n, dt)
    return {"m": m, "dtype": dt, "disp": disp}


def _slice_affected(mat):
    n = len(mat)
    if n < 2:
        return False
    # Already upper triangular matrices take the triangular fast path without calling CGEES/ZGEES
    if all(mat[i][j] == 0 for i in range(1, n) for j in range(i)):
        return False
    for i in range(n):
        if all(mat[i][j] == 0 for j in range(n) if j != i):
            return True
        if all(mat[j][i] == 0 for j in range(n) if j != i):
            return True
    return False


def applies(p):
    if not p.get("dtype", "complex128").startswith("complex"):
        return False
    m = p["m"]
    if isinstance(m[0][0], list):
        return any(_slice_affected(sl) for sl in m)
    return _slice_affected(m)


def workaround(p):
    import numpy as np
    from scipy.linalg import schur, sqrtm

    dt = np.dtype(p.get("dtype", "complex128"))
    a = np.array(p["m"], dtype=dt)
    original = a.copy()
    t_mat, z_mat = schur(original, output="complex")
    t_root = sqrtm(t_mat)
    root = (z_mat @ t_root @ np.swapaxes(z_mat.conj(), -1, -2)).astype(dt)
    c_dt = np.complex128 if np.iscomplexobj(original) else np.float64
    r64 = root.astype(c_dt)
    a64 = original.astype(c_dt)
    err = float(np.max(np.abs(r64 @ r64 - a64)))
    if dt in (np.dtype("float32"), np.dtype("complex64")) and err <= 1e-4:
        return 0.0
    return err
