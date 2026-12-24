import random

FLOAT_OR_COMPLEX = ("float64", "float32", "complex128", "complex64")


def sample(rng: random.Random):
    is_2d = rng.random() < 0.75
    fn = rng.choice(["zpk2tf", "zpk2tf", "zpk2ss", "to_tf", "to_ss"])
    dtype = rng.choice(["float64", "float64", "float32", "complex128", "complex64"])
    if fn in ("zpk2ss", "to_ss") and dtype.startswith("complex"):
        dtype = "float64"

    nzeros = rng.choice([0, 1, 2, 3] if fn == "zpk2tf" else [1, 2, 3])
    npoles = rng.randint(max(1, nzeros), 3)

    def draw_zero():
        re = rng.choice([-3.0, -1.5, -0.5, 0.0, 0.5, 1.0, 2.0])
        if dtype.startswith("complex") and rng.random() < 0.6:
            im = rng.choice([-2.0, -1.0, 0.5, 1.5])
            return [re, im]
        return [re, 0.0] if dtype.startswith("complex") else re

    if is_2d:
        nrows = rng.choice([1, 2, 3])
        z = [[draw_zero() for _ in range(nzeros)] for _ in range(nrows)]
        if dtype.startswith("complex") and nzeros >= 1 and abs(sum(v[1] for v in z[0])) < 1e-9:
            z[0][0] = [z[0][0][0], 1.5]
    else:
        nrows = 1
        z = [rng.choice([-2.0, -0.5, 0.0, 1.0, 2.0]) for _ in range(max(1, nzeros))]
        if dtype.startswith("complex"):
            dtype = "float64"

    poles = [rng.choice([-3.0, -2.0, -1.0, 0.5, 1.5, 3.0]) for _ in range(npoles)]

    if fn in ("zpk2ss", "to_ss", "to_tf"):
        k_choices = [2.5, -1.75, 3.25, -1.25, 2.0, 3, -2.0, 1.0]
    else:
        k_choices = [2.5, 0.5, -1.75, 3.25, -0.5, 2.0, 3, 0.0, -2.0]

    k_mode = rng.choice(["scalar", "scalar", "len1", "row_list"])
    if is_2d and k_mode == "len1":
        k = [rng.choice(k_choices)]
    elif is_2d and k_mode == "row_list":
        k = [rng.choice(k_choices) for _ in range(nrows)]
    else:
        k = rng.choice(k_choices)

    return {"z": z, "p": poles, "k": k, "dtype": dtype, "fn": fn}


def applies(p):
    if p.get("dtype", "float64") not in FLOAT_OR_COMPLEX:
        return False
    z = p["z"]
    if not z or not isinstance(z[0], list):
        return False
    k = p["k"]
    ks = k if isinstance(k, list) else [k]
    return any(float(v) != int(float(v)) for v in ks)


def workaround(p):
    import numpy as np
    from scipy.signal import zpk2tf, tf2ss

    dt_name = p.get("dtype", "float64")
    dt = getattr(np, dt_name)
    z_raw = p["z"]
    is_2d = bool(z_raw) and isinstance(z_raw[0], list)
    if is_2d:
        if z_raw[0] and isinstance(z_raw[0][0], list):
            rows_c = [[complex(v[0], v[1]) for v in row] for row in z_raw]
        else:
            rows_c = [[complex(v, 0.0) for v in row] for row in z_raw]
        z = np.empty((len(rows_c), len(rows_c[0])), dtype=dt)
        for i, row in enumerate(rows_c):
            for j, val in enumerate(row):
                z[i, j] = val if dt_name.startswith("complex") else val.real
    else:
        z = np.array(z_raw, dtype=dt)

    p_ = np.array(p["p"], dtype=np.float32 if dt_name in ("float32", "complex64") else np.float64)
    k_raw = p["k"]
    if z.ndim == 1:
        b, a = zpk2tf(z, p_, k_raw)
        b_2d = np.atleast_2d(b)
    else:
        ks = k_raw if isinstance(k_raw, list) else [k_raw] * z.shape[0]
        if len(ks) == 1:
            ks = ks * z.shape[0]
        rows = [zpk2tf(z[i], p_, ks[i]) for i in range(z.shape[0])]
        b_2d = np.vstack([np.atleast_1d(r[0]) for r in rows])
        a = rows[0][1]

    fn = p.get("fn", "zpk2tf")
    if fn in ("zpk2ss", "to_ss"):
        A, B, C, D = tf2ss(b_2d, a)
        s0 = 10.5
        n = A.shape[0]
        M = s0 * np.eye(n, dtype=complex) - A.astype(complex)
        x_vec = np.linalg.solve(M, B[:, 0].astype(complex)) if n else np.zeros(0, dtype=complex)
        C_2d = np.atleast_2d(C).astype(complex)
        D_2d = np.atleast_2d(D).astype(complex)
        h = C_2d @ x_vec + D_2d[:, 0]
        return {"h": [[float(v.real), float(v.imag)] for v in h.tolist()]}

    return {
        "b": [[[float(complex(v).real), float(complex(v).imag)] for v in row] for row in b_2d.tolist()],
        "a": [[float(complex(v).real), float(complex(v).imag)] for v in np.atleast_1d(a).tolist()],
    }
