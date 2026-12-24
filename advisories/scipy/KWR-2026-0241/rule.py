import math
import random


def sample(rng: random.Random):
    func = rng.choice(["p", "p_all"])
    n = rng.randint(0, 8)
    m_choices = [-1, 1, 2] if func == "p" else [1, 2]
    m = 0 if rng.random() < 0.7 else rng.choice(m_choices)
    if m != 0:
        x = rng.choice([1.0, -1.0])
    else:
        x = rng.choice([1.0, -1.0, 1.0, -1.0, 0.9999999, -0.9999999, 0.5, 0.0, -0.5])
    norm = rng.choice([True, True, False])
    diff_n = rng.choice([0, 1, 2])
    bc = rng.choice([2, 3])
    dtype = rng.choice(["float64", "float32", "complex128"])
    return {"func": func, "n": n, "m": m, "x": x, "norm": norm, "diff_n": diff_n, "bc": bc, "dtype": dtype}


def applies(p):
    return p["norm"] and p["m"] == 0 and abs(p["x"]) == 1.0


def workaround(p):
    import numpy as np
    from scipy.special import assoc_legendre_p, assoc_legendre_p_all

    dtype = p["dtype"]
    z = np.float32(p["x"]) if dtype == "float32" else (complex(p["x"], 0.0) if dtype == "complex128" else float(p["x"]))
    use_norm = p["norm"] and not (p["m"] == 0 and abs(p["x"]) == 1.0)
    if p["func"] == "p":
        res = assoc_legendre_p(p["n"], p["m"], z, branch_cut=p["bc"], norm=use_norm, diff_n=p["diff_n"])
        val = res[0]
    else:
        res = assoc_legendre_p_all(p["n"], p["m"], z, branch_cut=p["bc"], norm=use_norm, diff_n=p["diff_n"])
        val = res[0, p["n"], p["m"]]
    val = float(np.real(val))
    if p["norm"] and p["m"] == 0 and abs(p["x"]) == 1.0:
        val *= math.sqrt((2 * p["n"] + 1) / 2)
    return val
