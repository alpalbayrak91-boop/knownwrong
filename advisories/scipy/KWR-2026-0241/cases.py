"""scipy.special.assoc_legendre_p and assoc_legendre_p_all omit m=0 normalization at exact x = +-1 when norm=True."""
import math


def cases():
    return [
        ("p, n=0, m=0, x=1", True, {"func": "p", "n": 0, "m": 0, "x": 1.0, "norm": True, "diff_n": 0, "bc": 2, "dtype": "float64"}),
        ("p, n=2, m=0, x=-1", True, {"func": "p", "n": 2, "m": 0, "x": -1.0, "norm": True, "diff_n": 0, "bc": 2, "dtype": "float64"}),
        ("p, n=3, m=0, x=1, diff_n=1", True, {"func": "p", "n": 3, "m": 0, "x": 1.0, "norm": True, "diff_n": 1, "bc": 2, "dtype": "float64"}),
        ("p, n=2, m=0, x=1, complex128", True, {"func": "p", "n": 2, "m": 0, "x": 1.0, "norm": True, "diff_n": 0, "bc": 3, "dtype": "complex128"}),
        ("p_all, n=4, m=0, x=-1", True, {"func": "p_all", "n": 4, "m": 0, "x": -1.0, "norm": True, "diff_n": 0, "bc": 2, "dtype": "float64"}),
        ("p, n=2, m=0, interior x=0.5", False, {"func": "p", "n": 2, "m": 0, "x": 0.5, "norm": True, "diff_n": 0, "bc": 2, "dtype": "float64"}),
        ("p, n=2, m=0, x=0.9999999", False, {"func": "p", "n": 2, "m": 0, "x": 0.9999999, "norm": True, "diff_n": 0, "bc": 2, "dtype": "float64"}),
        ("p, n=2, m=0, x=1, norm=False", False, {"func": "p", "n": 2, "m": 0, "x": 1.0, "norm": False, "diff_n": 0, "bc": 2, "dtype": "float64"}),
        ("p_all, n=2, m=1, x=1", False, {"func": "p_all", "n": 2, "m": 1, "x": 1.0, "norm": True, "diff_n": 0, "bc": 2, "dtype": "float64"}),
    ]


def same(a, b):
    # float32 inputs and three-term recurrence accumulate up to ~3e-6 relative error
    # near x = +-1 at n=8 (e.g. float32(0.9999999)). The bug omits sqrt((2*n+1)/2)
    # completely, which is at least ~29% off relative to the true value (n=0).
    return math.isclose(a, b, rel_tol=1e-5, abs_tol=1e-300)


def expected(p):
    # Documented rule for norm=True:
    #   Pbar_n^m(x) = sqrt((2*n+1)/2 * (n-m)!/(n+m)!) * P_n^m(x).
    # For m=0, P_n^0 is the ordinary Legendre polynomial P_n and the factor is sqrt((2*n+1)/2).
    # For m != 0 at x = +-1, P_n^m(+-1) = 0.
    import struct

    n, m, x = p["n"], p["m"], float(p["x"])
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
