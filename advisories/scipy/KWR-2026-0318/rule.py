import random


def sample(rng: random.Random):
    func = rng.choice(["dct", "dst", "idct", "idst", "dctn", "dstn", "idctn", "idstn"])
    t = rng.choice([1, 2, 2, 3, 3, 4])
    dtype = rng.choice(["complex128", "complex64", "complex128", "float64", "float32"])
    norm = rng.choice(["ortho", "backward", "forward", None])
    orthogonalize = rng.choice([False, True, False, True, None])
    vals = [-2.5, -1.5, -0.5, 0.5, 1.0, 2.0, 3.0]
    if func.endswith("n") or rng.random() < 0.25:
        r_len = rng.randint(2, 4)
        c_len = rng.randint(2, 4)
        x = [[rng.choice(vals) for _ in range(c_len)] for _ in range(r_len)]
        im = [[rng.choice(vals) if rng.random() < 0.7 else 0.0 for _ in range(c_len)] for _ in range(r_len)]
    else:
        n = rng.randint(2, 6)
        x = [rng.choice(vals) for _ in range(n)]
        im = [rng.choice(vals) if rng.random() < 0.7 else 0.0 for _ in range(n)]
    p = {"func": func, "type": t, "x": x, "dtype": dtype, "norm": norm, "orthogonalize": orthogonalize}
    if dtype.startswith("complex"):
        p["im"] = im
    return p


def applies(p):
    if not p["dtype"].startswith("complex"):
        return False
    orth = p["orthogonalize"]
    norm = p["norm"]
    default_orth = norm == "ortho"
    if orth is None or bool(orth) == default_orth:
        return False
    func, t = p["func"], p["type"]
    if t == 4:
        return False
    if "dst" in func and t == 1:
        return False
    if "dct" in func and t == 1:
        x = p["x"]
        if isinstance(x[0], list):
            axes_lens = [len(x), len(x[0])] if func.endswith("n") else [len(x[0])]
        else:
            axes_lens = [len(x)]
        if all(n < 3 for n in axes_lens):
            return False
    return True


def workaround(p):
    import numpy as np
    from scipy import fft

    if p["dtype"].startswith("complex"):
        im = p.get("im")
        if im is None:
            arr = np.asarray(p["x"], dtype=p["dtype"])
        else:
            arr = (np.asarray(p["x"], dtype=float) + 1j * np.asarray(im, dtype=float)).astype(p["dtype"])
    else:
        arr = np.asarray(p["x"], dtype=p["dtype"])
    fn = getattr(fft, p["func"])
    kw = {"type": p["type"], "norm": p["norm"], "orthogonalize": p["orthogonalize"]}
    if np.iscomplexobj(arr):
        y = fn(arr.real, **kw) + 1j * fn(arr.imag, **kw)
    else:
        y = fn(arr, **kw)
    return [[float(v.real), float(v.imag)] for v in np.asarray(y).ravel()]
