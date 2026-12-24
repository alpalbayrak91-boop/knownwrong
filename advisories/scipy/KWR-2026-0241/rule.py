import random


def sample(rng: random.Random):
    func = rng.choice(["scalar", "scalar", "all"])
    n = rng.randint(0, 8)
    nonzero_m = [k for k in range(1 if func == "all" else -n, n + 1) if k != 0]
    m = 0 if (rng.random() < 0.8 or not nonzero_m) else rng.choice(nonzero_m)
    if m == 0:
        x = rng.choice([1.0, -1.0, 1.0, -1.0, 0.5, -0.5, 0.0, 1.0 - 1e-12, -1.0 + 1e-12])
    else:
        x = rng.choice([1.0, -1.0])
    if x in (1.0, -1.0):
        dtype = rng.choice(["float64", "float32", "complex128", "int"])
    elif abs(abs(x) - 1.0) < 1e-6:
        dtype = rng.choice(["float64", "complex128"])
    else:
        dtype = rng.choice(["float64", "float32", "complex128"])
    return {
        "n": n,
        "m": m,
        "x": x,
        "norm": rng.choice([True, True, True, False]),
        "diff_n": rng.choice([0, 0, 1, 2]),
        "branch_cut": rng.choice([2, 3]),
        "func": func,
        "dtype": dtype,
    }


def applies(p):
    return bool(p["norm"]) and p["m"] == 0 and (p["x"] == 1.0 or p["x"] == -1.0)


def workaround(p):
    import math
    import numpy as np
    from scipy.special import assoc_legendre_p, assoc_legendre_p_all

    dtype = p.get("dtype", "float64")
    if dtype == "float32":
        z = np.float32(p["x"])
    elif dtype == "complex128":
        z = complex(p["x"], 0.0)
    elif dtype == "int":
        z = int(p["x"])
    else:
        z = float(p["x"])
    diff_n = p.get("diff_n", 0)
    branch_cut = p.get("branch_cut", 2)
    at_pole_m0 = bool(p["norm"]) and p["m"] == 0 and (p["x"] == 1.0 or p["x"] == -1.0)
    use_norm = False if at_pole_m0 else bool(p["norm"])
    if p.get("func", "scalar") == "all":
        res = assoc_legendre_p_all(p["n"], p["m"], z, diff_n=diff_n, branch_cut=branch_cut, norm=use_norm)
        val = res[0, p["n"], p["m"]]
    else:
        res = assoc_legendre_p(p["n"], p["m"], z, diff_n=diff_n, branch_cut=branch_cut, norm=use_norm)
        val = res[0]
    if at_pole_m0:
        val = val * math.sqrt((2 * p["n"] + 1) / 2)
    return float(val.real) if hasattr(val, "real") else float(val)
