"""Complex scipy.fft DCT/DST 1D and N-D transforms drop the orthogonalize argument."""
import math


def cases():
    x1 = [1.0, -2.0, 0.5, 3.0]
    im1 = [0.5, 1.0, -0.25, 0.0]
    x2 = [[1.0, -2.0, 0.5], [2.5, 0.0, -1.0]]
    im2 = [[0.25, -0.5, 1.0], [0.0, 1.5, -0.25]]
    return [
        ("DCT-I, complex128, ortho, orthogonalize=False", True,
         {"func": "dct", "type": 1, "x": x1, "im": im1, "dtype": "complex128",
          "norm": "ortho", "orthogonalize": False}),
        ("DCT-II, complex64, backward, orthogonalize=True", True,
         {"func": "dct", "type": 2, "x": x1, "im": im1, "dtype": "complex64",
          "norm": "backward", "orthogonalize": True}),
        ("IDST-III, complex128, forward, orthogonalize=True", True,
         {"func": "idst", "type": 3, "x": x1, "im": im1, "dtype": "complex128",
          "norm": "forward", "orthogonalize": True}),
        ("DCTN-II, 2D complex128, ortho, orthogonalize=False", True,
         {"func": "dctn", "type": 2, "x": x2, "im": im2, "dtype": "complex128",
          "norm": "ortho", "orthogonalize": False}),
        ("IDSTN-II, 2D complex128, None, orthogonalize=True", True,
         {"func": "idstn", "type": 2, "x": x2, "im": im2, "dtype": "complex128",
          "norm": None, "orthogonalize": True}),
        ("DCT-I, real float64 near miss", False,
         {"func": "dct", "type": 1, "x": x1, "dtype": "float64",
          "norm": "ortho", "orthogonalize": False}),
        ("DCT-II, default orthogonalize=None near miss", False,
         {"func": "dct", "type": 2, "x": x1, "im": im1, "dtype": "complex128",
          "norm": "ortho", "orthogonalize": None}),
        ("DST-I, complex128, ortho, orthogonalize=False near miss", False,
         {"func": "dst", "type": 1, "x": x1, "im": im1, "dtype": "complex128",
          "norm": "ortho", "orthogonalize": False}),
        ("DCT-IV, complex128, backward, orthogonalize=True near miss", False,
         {"func": "dct", "type": 4, "x": x1, "im": im1, "dtype": "complex128",
          "norm": "backward", "orthogonalize": True}),
        ("DCT-I, length 2 endpoint cancellation near miss", False,
         {"func": "dct", "type": 1, "x": [1.5, -2.0], "im": [-0.5, 1.25], "dtype": "complex128",
          "norm": "ortho", "orthogonalize": False}),
    ]


def observed(p):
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
    y = fn(arr, type=p["type"], norm=p["norm"], orthogonalize=p["orthogonalize"])
    return [[float(v.real), float(v.imag)] for v in np.asarray(y).ravel()]


def _r2r_1d(kind, t, x, norm, orthogonalize):
    n = len(x)
    root2 = math.sqrt(2.0)
    vals = [float(v) for v in x]
    eff_orth = (norm == "ortho") if orthogonalize is None else bool(orthogonalize)
    if eff_orth:
        if kind == "dct" and t == 1:
            vals[0] *= root2
            vals[-1] *= root2
        elif kind == "dct" and t == 3:
            vals[0] *= root2
        elif kind == "dst" and t == 3:
            vals[-1] *= root2

    out = []
    for k in range(n):
        if kind == "dct" and t == 1:
            s = vals[0] + ((-1) ** k) * vals[-1]
            s += 2.0 * sum(vals[i] * math.cos(math.pi * k * i / (n - 1)) for i in range(1, n - 1))
        elif kind == "dct" and t == 2:
            s = 2.0 * sum(vals[i] * math.cos(math.pi * k * (2 * i + 1) / (2 * n)) for i in range(n))
        elif kind == "dct" and t == 3:
            s = vals[0] + 2.0 * sum(vals[i] * math.cos(math.pi * i * (2 * k + 1) / (2 * n)) for i in range(1, n))
        elif kind == "dct" and t == 4:
            s = 2.0 * sum(vals[i] * math.cos(math.pi * (2 * k + 1) * (2 * i + 1) / (4 * n)) for i in range(n))
        elif kind == "dst" and t == 1:
            s = 2.0 * sum(vals[i] * math.sin(math.pi * (k + 1) * (i + 1) / (n + 1)) for i in range(n))
        elif kind == "dst" and t == 2:
            s = 2.0 * sum(vals[i] * math.sin(math.pi * (k + 1) * (2 * i + 1) / (2 * n)) for i in range(n))
        elif kind == "dst" and t == 3:
            s = ((-1) ** k) * vals[-1] + 2.0 * sum(
                vals[i] * math.sin(math.pi * (i + 1) * (2 * k + 1) / (2 * n)) for i in range(n - 1)
            )
        else:
            s = 2.0 * sum(vals[i] * math.sin(math.pi * (2 * k + 1) * (2 * i + 1) / (4 * n)) for i in range(n))
        out.append(s)

    if kind == "dct" and t == 1:
        denom = 2.0 * (n - 1)
    elif kind == "dst" and t == 1:
        denom = 2.0 * (n + 1)
    else:
        denom = 2.0 * n

    eff_norm = "backward" if norm is None else norm
    if eff_norm == "backward":
        scale = 1.0
    elif eff_norm == "forward":
        scale = 1.0 / denom
    else:
        scale = 1.0 / math.sqrt(denom)
    out = [scale * v for v in out]

    if eff_orth:
        if kind == "dct" and t == 1:
            out[0] /= root2
            out[-1] /= root2
        elif kind == "dct" and t == 2:
            out[0] /= root2
        elif kind == "dst" and t == 2:
            out[-1] /= root2
    return out


def _apply_real(func, t, data, norm, orthogonalize):
    inv = func.startswith("i")
    is_nd = func.endswith("n")
    kind = "dct" if "dct" in func else "dst"
    fwd_t = {1: 1, 2: 3, 3: 2, 4: 4}[t] if inv else t
    eff_norm = "backward" if norm is None else norm
    if inv:
        fwd_norm = {"backward": "forward", "forward": "backward", "ortho": "ortho"}[eff_norm]
    else:
        fwd_norm = eff_norm

    if not isinstance(data[0], list):
        return _r2r_1d(kind, fwd_t, data, fwd_norm, orthogonalize)

    rows_done = [_r2r_1d(kind, fwd_t, row, fwd_norm, orthogonalize) for row in data]
    if not is_nd:
        return [v for row in rows_done for v in row]
    m, n = len(rows_done), len(rows_done[0])
    cols_done = []
    for c in range(n):
        col = [rows_done[r][c] for r in range(m)]
        cols_done.append(_r2r_1d(kind, fwd_t, col, fwd_norm, orthogonalize))
    return [cols_done[c][r] for r in range(m) for c in range(n)]


def expected(p):
    re_out = _apply_real(p["func"], p["type"], p["x"], p["norm"], p["orthogonalize"])
    if p["dtype"].startswith("complex"):
        im = p.get("im")
        if im is None:
            im_out = [0.0] * len(re_out)
        else:
            im_out = _apply_real(p["func"], p["type"], im, p["norm"], p["orthogonalize"])
    else:
        im_out = [0.0] * len(re_out)
    return [[float(r), float(i)] for r, i in zip(re_out, im_out)]


def same(a, b):
    if isinstance(a, list):
        return len(a) == len(b) and all(same(x, y) for x, y in zip(a, b))
    return math.isclose(float(a), float(b), rel_tol=1e-5, abs_tol=1e-5)
