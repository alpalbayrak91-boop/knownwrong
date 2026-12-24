"""scipy.special.assoc_legendre_p(_all)(norm=True) omits normalization for m=0 at x = ±1."""
import math
import struct


def cases():
    return [
        ("n=0, m=0, x=1", True, {"n": 0, "m": 0, "x": 1.0, "norm": True}),
        ("n=2, m=0, x=1", True, {"n": 2, "m": 0, "x": 1.0, "norm": True}),
        ("n=2, m=0, x=-1", True, {"n": 2, "m": 0, "x": -1.0, "norm": True}),
        ("n=3, m=0, x=1, diff_n=1", True, {"n": 3, "m": 0, "x": 1.0, "norm": True, "diff_n": 1}),
        ("assoc_legendre_p_all, n=4, m=0, x=-1", True, {"n": 4, "m": 0, "x": -1.0, "norm": True, "func": "all"}),
        ("n=2, m=0, interior x=0.5", False, {"n": 2, "m": 0, "x": 0.5, "norm": True}),
        ("n=3, m=0, x=1-1e-12", False, {"n": 3, "m": 0, "x": 1.0 - 1e-12, "norm": True}),
        ("n=2, m=1, x=1, norm=True", False, {"n": 2, "m": 1, "x": 1.0, "norm": True}),
        ("n=2, m=0, x=1, norm=False", False, {"n": 2, "m": 0, "x": 1.0, "norm": False}),
    ]


def _f32(x):
    return struct.unpack("f", struct.pack("f", x))[0]


def expected(p):
    # Documented rule for norm=True:
    #   Pbar_n^m(x) = sqrt((2*n+1)/2 * (n-m)!/(n+m)!) * P_n^m(x).
    # For m != 0 and x = ±1, P_n^m(±1) = 0.
    # For m = 0, P_n^0 is the ordinary Legendre polynomial P_n and the
    # normalization factor reduces to sqrt((2*n+1)/2).
    n, m, x = p["n"], p["m"], float(p["x"])
    if m != 0:
        if x == 1.0 or x == -1.0:
            return 0.0
    previous, current = 1.0, x
    if n == 0:
        value = previous
    else:
        for k in range(2, n + 1):
            previous, current = current, ((2 * k - 1) * x * current - (k - 1) * previous) / k
        value = current
    if p["norm"]:
        value *= math.sqrt((2 * n + 1) / 2)
    return value


def same(a, b):
    # assoc_legendre_p returns float32 (~1.2e-7 precision) for float32 inputs,
    # whereas the missing sqrt((2*n+1)/2) factor is at least 29% off (at n=0).
    return math.isclose(a, b, rel_tol=1e-6, abs_tol=1e-12)


def observed(p):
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
    if p.get("func", "scalar") == "all":
        res = assoc_legendre_p_all(p["n"], p["m"], z, diff_n=diff_n, branch_cut=branch_cut, norm=p["norm"])
        val = res[0, p["n"], p["m"]]
    else:
        res = assoc_legendre_p(p["n"], p["m"], z, diff_n=diff_n, branch_cut=branch_cut, norm=p["norm"])
        val = res[0]
    return float(val.real) if hasattr(val, "real") else float(val)
