"""xarray.corr omits the complex conjugate in the covariance for complex DataArrays."""
import cmath


def cases():
    return [
        ("self-correlation, complex", True, {"x": [1 + 2j, 2 - 1j, 3 + 0.5j, 4 - 3j], "y": None}),
        ("two complex arrays", True, {"x": [1 + 1j, 2 + 0j, 3 - 1j, 4 + 2j], "y": [0 + 1j, 1 - 1j, 2 + 2j, 3 + 0j]}),
        ("proportional purely imaginary arrays", True, {"x": [1j, 2j, 3j, 4j], "y": [2j, 4j, 6j, 8j]}),
        ("real arrays", False, {"x": [1.0, 2.0, 3.0, 4.0], "y": [2.0, 4.0, 6.0, 8.0]}),
        ("real arrays, negative correlation", False, {"x": [1.0, 2.0, 3.0, 4.0], "y": [4.0, 3.0, 2.0, 1.0]}),
        ("complex array with zero imaginary part", False, {"x": [1 + 0j, 2 + 0j, 3 + 0j, 4 + 0j], "y": [2 + 0j, 4 + 0j, 6 + 0j, 8 + 0j]}),
        ("constant imaginary part cancels in the mean", False, {"x": [1 + 5j, 2 + 5j, 3 + 5j, 4 + 5j], "y": [2 + 5j, 4 + 5j, 6 + 5j, 8 + 5j]}),
    ]


def observed(p):
    import xarray as xr
    x = xr.DataArray(p["x"])
    y = x if p["y"] is None else xr.DataArray(p["y"])
    return complex(xr.corr(x, y).item())


def expected(p):
    # Pearson correlation generalised to complex variables:
    #   r = sum(conj(x - mean(x)) * (y - mean(y))) / sqrt(sum|x-mean(x)|^2 * sum|y-mean(y)|^2)
    # For real inputs this reduces to the usual formula, and for x == y it gives 1.
    x = [complex(v) for v in p["x"]]
    y = x if p["y"] is None else [complex(v) for v in p["y"]]
    mx = sum(x) / len(x)
    my = sum(y) / len(y)
    num = sum((a - mx).conjugate() * (b - my) for a, b in zip(x, y))
    dx = sum(abs(a - mx) ** 2 for a in x)
    dy = sum(abs(b - my) ** 2 for b in y)
    return num / cmath.sqrt(dx * dy)


def same(a, b):
    # The fixed release conjugates the first argument instead of the second, so the
    # sign of the imaginary part is a convention; compare |r| and the real part.
    return abs(abs(a) - abs(b)) < 1e-9 and abs(a.real - b.real) < 1e-9
