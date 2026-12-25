import math
import random
import struct


def _converted_x(p):
    x = float(p["x"])
    if p["dtype"] == "float32":
        return struct.unpack("f", struct.pack("f", x))[0]
    return x


def sample(rng: random.Random):
    func = rng.choice(["p", "p_all"])
    bc = rng.choice([2, 3])
    dtype = rng.choice(["float64", "float32", "complex128"])
    diff_n = rng.choice([0, 1, 2])
    mode = rng.randrange(6)

    if mode == 0:
        n = rng.randint(0, 14)
        x = rng.choice([-1.0, 1.0])
        return {"func": func, "n": n, "m": 0, "x": x, "norm": True, "diff_n": diff_n, "bc": bc, "dtype": dtype}
    if mode == 1:
        n = rng.randint(0, 12)
        sign = rng.choice([-1.0, 1.0])
        eps = rng.uniform(1e-12, 2.8e-8)
        return {"func": func, "n": n, "m": 0, "x": sign * (1.0 - eps), "norm": True, "diff_n": diff_n, "bc": bc, "dtype": "float32"}
    if mode == 2:
        n = rng.randint(0, 14)
        x = rng.choice([-1.0, 1.0])
        return {"func": func, "n": n, "m": 0, "x": x, "norm": False, "diff_n": diff_n, "bc": bc, "dtype": dtype}
    if mode == 3:
        n = rng.randint(1, 10)
        m = rng.randint(1, n)
        if func == "p" and rng.random() < 0.4:
            m = -m
        return {"func": func, "n": n, "m": m, "x": rng.choice([-1.0, 1.0]), "norm": rng.choice([True, False]), "diff_n": diff_n, "bc": bc, "dtype": dtype}
    if mode == 4:
        n = rng.randint(0, 14)
        sign = rng.choice([-1.0, 1.0])
        delta = 10.0 ** rng.uniform(-5.5, -1.0)
        return {"func": func, "n": n, "m": 0, "x": sign * (1.0 - delta), "norm": rng.choice([True, False]), "diff_n": diff_n, "bc": bc, "dtype": dtype}
    if func == "p" and rng.random() < 0.2:
        return {"func": "p", "n": rng.choice([-3, -2, -1]), "m": 0, "x": rng.choice([-1.0, 0.5, 1.0]), "norm": True, "diff_n": diff_n, "bc": bc, "dtype": dtype}
    n = rng.randint(0, 12)
    return {"func": func, "n": n, "m": 0, "x": round(rng.uniform(-0.95, 0.95), 6), "norm": rng.choice([True, False]), "diff_n": diff_n, "bc": bc, "dtype": dtype}


def applies(p):
    return p["norm"] and p["m"] == 0 and p["n"] >= 0 and abs(_converted_x(p)) == 1.0


def workaround(p):
    import numpy as np
    from scipy.special import assoc_legendre_p, assoc_legendre_p_all

    dtype = p["dtype"]
    z = np.float32(p["x"]) if dtype == "float32" else (complex(p["x"], 0.0) if dtype == "complex128" else float(p["x"]))
    endpoint = float(np.abs(z)) == 1.0
    use_norm = p["norm"] and not (p["m"] == 0 and p["n"] >= 0 and endpoint)
    if p["func"] == "p":
        res = assoc_legendre_p(p["n"], p["m"], z, branch_cut=p["bc"], norm=use_norm, diff_n=p["diff_n"])
        val = res[0]
    else:
        res = assoc_legendre_p_all(p["n"], p["m"], z, branch_cut=p["bc"], norm=use_norm, diff_n=p["diff_n"])
        val = res[0, p["n"], p["m"]]
    val = float(np.real(val))
    if p["norm"] and p["m"] == 0 and p["n"] >= 0 and endpoint:
        val *= math.sqrt((2 * p["n"] + 1) / 2)
    return val
