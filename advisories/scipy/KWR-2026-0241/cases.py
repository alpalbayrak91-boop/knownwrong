"""scipy.special.assoc_legendre_p and assoc_legendre_p_all omit m=0 normalization when z converts to +-1."""
import math
import struct


def cases():
    return [
        ("p, n=0, m=0, x=1", True, {"func": "p", "n": 0, "m": 0, "x": 1.0, "norm": True, "diff_n": 0, "bc": 2, "dtype": "float64"}),
        ("p, n=2, m=0, x=-1", True, {"func": "p", "n": 2, "m": 0, "x": -1.0, "norm": True, "diff_n": 0, "bc": 2, "dtype": "float64"}),
        ("p, n=3, m=0, x=1, diff_n=1 (index 0 value)", True, {"func": "p", "n": 3, "m": 0, "x": 1.0, "norm": True, "diff_n": 1, "bc": 2, "dtype": "float64"}),
        ("p, n=2, m=0, x=1, complex128", True, {"func": "p", "n": 2, "m": 0, "x": 1.0, "norm": True, "diff_n": 0, "bc": 3, "dtype": "complex128"}),
        ("p_all, n=4, m=0, x=-1", True, {"func": "p_all", "n": 4, "m": 0, "x": -1.0, "norm": True, "diff_n": 0, "bc": 2, "dtype": "float64"}),
        ("p, float32 value rounding to 1.0", True, {"func": "p", "n": 5, "m": 0, "x": 0.999999985, "norm": True, "diff_n": 0, "bc": 2, "dtype": "float32"}),
        ("p, n=2, m=0, interior x=0.5", False, {"func": "p", "n": 2, "m": 0, "x": 0.5, "norm": True, "diff_n": 0, "bc": 2, "dtype": "float64"}),
        ("p, n=2, m=0, x=0.999999, float32 interior", False, {"func": "p", "n": 2, "m": 0, "x": 0.999999, "norm": True, "diff_n": 0, "bc": 2, "dtype": "float32"}),
        ("p, n=2, m=0, x=1, norm=False", False, {"func": "p", "n": 2, "m": 0, "x": 1.0, "norm": False, "diff_n": 0, "bc": 2, "dtype": "float64"}),
        ("p_all, n=2, m=1, x=1", False, {"func": "p_all", "n": 2, "m": 1, "x": 1.0, "norm": True, "diff_n": 0, "bc": 2, "dtype": "float64"}),
    ]


def same(a, b):
    return math.isclose(a, b, rel_tol=3e-5, abs_tol=1e-300)


def expected(p):
    n, m, x = p["n"], p["m"], float(p["x"])
    if n < 0:
        return 0.0
    if p["dtype"] == "float32":
        x = struct.unpack("f", struct.pack("f", x))[0]
    if m != 0:
        if abs(x) == 1.0:
            return 0.0
        raise ValueError("expected() handles m=0 or endpoint m!=0 only")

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


def observed(p):
    import numpy as np
    from scipy.special import assoc_legendre_p, assoc_legendre_p_all

    dtype = p["dtype"]
    z = np.float32(p["x"]) if dtype == "float32" else (complex(p["x"], 0.0) if dtype == "complex128" else float(p["x"]))
    if p["func"] == "p":
        res = assoc_legendre_p(p["n"], p["m"], z, branch_cut=p["bc"], norm=p["norm"], diff_n=p["diff_n"])
        val = res[0]
    else:
        res = assoc_legendre_p_all(p["n"], p["m"], z, branch_cut=p["bc"], norm=p["norm"], diff_n=p["diff_n"])
        val = res[0, p["n"], p["m"]]
    return float(np.real(val))
