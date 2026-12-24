import random


def sample(rng: random.Random):
    is_2d = rng.random() < 0.75
    fn = rng.choice(["zpk2tf", "zpk2tf", "zpk2ss"])
    dtype = rng.choice(["float64", "float64", "float32"])
    nzeros = rng.randint(1, 3)
    if is_2d:
        nrows = rng.randint(1, 3)
        z = [[float(rng.randint(-3, 3)) for _ in range(nzeros)] for _ in range(nrows)]
    else:
        nrows = 1
        z = [float(rng.randint(-3, 3)) for _ in range(nzeros)]
    p = [float(rng.randint(-3, 3)) for _ in range(nzeros)] if fn == "zpk2ss" else [
        float(rng.randint(-3, 3)) for _ in range(rng.randint(1, 3))
    ]
    if fn == "zpk2ss":
        # Avoid all-|k| < 1 for zpk2ss, which truncates b to 0 and emits BadCoefficients.
        k_choices = [2.5, -1.75, 3.25, -2.5, 2.0, 3, -2.0]
    else:
        k_choices = [2.5, 0.5, -1.75, 3.25, -0.5, 2.0, 3, 0.0, -2.0]
    if is_2d and rng.random() < 0.3:
        k = [rng.choice(k_choices) for _ in range(nrows)]
    else:
        k = rng.choice(k_choices)
    return {"z": z, "p": p, "k": k, "dtype": dtype, "fn": fn}


def applies(p):
    z = p["z"]
    if not z or not isinstance(z[0], list):
        return False
    k = p["k"]
    ks = k if isinstance(k, list) else [k]
    return any(float(v) != int(float(v)) for v in ks)


def workaround(p):
    import numpy as np
    from scipy.signal import zpk2tf, tf2ss
    z = np.array(p["z"], dtype=p.get("dtype", "float64"))
    p_ = np.array(p["p"], dtype=p.get("dtype", "float64"))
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
    if p.get("fn", "zpk2tf") == "zpk2ss":
        _, _, _, d = tf2ss(b_2d, a)
        return {"d": [float(v) for v in np.atleast_1d(d).ravel().tolist()]}
    return {"b": [[float(v) for v in row] for row in b_2d.tolist()],
            "a": [float(v) for v in np.atleast_1d(a).tolist()]}
