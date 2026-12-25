"""xarray.corr and xarray.cov omit the complex conjugate for complex DataArrays."""
import cmath


def cases():
    return [
        ("corr self-correlation, complex", True, {
            "api": "corr", "dtype": "complex128", "ddof": 1,
            "x": [1 + 2j, 2 - 1j, 3 + 0.5j, 4 - 3j], "y": None,
        }),
        ("cov two complex arrays", True, {
            "api": "cov", "dtype": "complex128", "ddof": 1,
            "x": [1 + 1j, 2 + 0j, 3 - 1j, 4 + 2j],
            "y": [0 + 1j, 1 - 1j, 2 + 2j, 3 + 0j],
        }),
        ("corr proportional purely imaginary", True, {
            "api": "corr", "dtype": "complex128", "ddof": 1,
            "x": [1j, 2j, 3j, 4j], "y": [2j, 4j, 6j, 8j],
        }),
        ("cov complex64 with NaN and ddof=0", True, {
            "api": "cov", "dtype": "complex64", "ddof": 0,
            "x": [1 + 2j, None, 3 + 0.5j, 4 - 3j],
            "y": [0 + 1j, 1 - 1j, 2 + 2j, 3 + 0j],
        }),
        ("real arrays", False, {
            "api": "corr", "dtype": "float64", "ddof": 1,
            "x": [1.0, 2.0, 3.0, 4.0], "y": [2.0, 4.0, 6.0, 8.0],
        }),
        ("constant imaginary part cancels in mean", False, {
            "api": "cov", "dtype": "complex128", "ddof": 1,
            "x": [1 + 5j, 2 + 5j, 3 + 5j, 4 + 5j],
            "y": [2 + 3j, 4 + 3j, 6 + 3j, 8 + 3j],
        }),
        ("one real and one complex", False, {
            "api": "corr", "dtype": "complex128", "ddof": 1,
            "x": [1 + 0j, 2 + 0j, 3 + 0j, 4 + 0j],
            "y": [0 + 1j, 1 - 1j, 2 + 2j, 3 + 0j],
        }),
    ]


def observed(p):
    import numpy as np
    import xarray as xr

    dt = getattr(np, p.get("dtype", "complex128"))
    x_vals = [np.nan if v is None else v for v in p["x"]]
    x = xr.DataArray(np.array(x_vals, dtype=dt), dims="t")
    if p["y"] is None:
        y = x
    else:
        y_vals = [np.nan if v is None else v for v in p["y"]]
        y = xr.DataArray(np.array(y_vals, dtype=dt), dims="t")
    if p.get("api", "corr") == "cov":
        return complex(xr.cov(x, y, ddof=p.get("ddof", 1)).item())
    return complex(xr.corr(x, y).item())


def expected(p):
    raw_x = p["x"]
    raw_y = raw_x if p["y"] is None else p["y"]
    pairs = [(complex(a), complex(b)) for a, b in zip(raw_x, raw_y) if a is not None and b is not None]
    n = len(pairs)
    mx = sum(a for a, _ in pairs) / n
    my = sum(b for _, b in pairs) / n
    u = [a - mx for a, _ in pairs]
    v = [b - my for _, b in pairs]
    num = sum(a.conjugate() * b for a, b in zip(u, v))
    if p.get("api", "corr") == "cov":
        return num / (n - p.get("ddof", 1))
    dx = sum(abs(a) ** 2 for a in u)
    dy = sum(abs(b) ** 2 for b in v)
    return num / cmath.sqrt(dx * dy)


def same(a, b):
    # Convention-independent: conj(u)*v and u*conj(v) share real part and magnitude.
    scale = max(abs(a), abs(b), 1.0e-12)
    tol = 1e-4 * scale
    return abs(abs(a) - abs(b)) <= tol and abs(a.real - b.real) <= tol
