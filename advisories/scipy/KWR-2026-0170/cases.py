"""scipy.linalg.sqrtm corrupts Schur vectors when CGEES/ZGEES isolates any row or column."""


def cases():
    return [
        ("issue reproducer: leading isolated 1x1 block (complex128)", True,
         {"m": [[1, 0, 0], [0, 1, -1j], [0, 1j, 2]], "dtype": "complex128"}),
        ("2x2 lower-triangular complex128 matrix (not block diagonal!)", True,
         {"m": [[4, 0], [1j, 9]], "dtype": "complex128"}),
        ("2x2 lower-triangular complex64 matrix", True,
         {"m": [[4, 0], [1j, 9]], "dtype": "complex64"}),
        ("3x3 non-block-diagonal matrix with isolated column 0 only", True,
         {"m": [[4, 2j, 0], [0, 1, -1j], [0, 1j, 2]], "dtype": "complex128"}),
        ("3x3 middle isolated 1x1 entry", True,
         {"m": [[1, 0, -1j], [0, 3, 0], [1j, 0, 2]], "dtype": "complex128"}),
        ("complex128 dtype with zero imaginary parts and isolated row/column", True,
         {"m": [[1.0, 0.0, 0.0], [0.0, 2.0, -1.0], [0.0, 1.0, 3.0]], "dtype": "complex128"}),
        ("near miss: real float64 dtype with the same block structure", False,
         {"m": [[1.0, 0.0, 0.0], [0.0, 1.0, -1.0], [0.0, 1.0, 2.0]], "dtype": "float64"}),
        ("near miss: 2x2 upper-triangular complex128 matrix bypasses ZGEES", False,
         {"m": [[4, 1j], [0, 9]], "dtype": "complex128"}),
        ("near miss: 3x3 upper-triangular complex128 matrix with isolated block", False,
         {"m": [[1 + 1j, 0, 0], [0, 4, 2j], [0, 0, 9]], "dtype": "complex128"}),
        ("near miss: 4x4 block-diagonal with two 2x2 blocks (no isolated row or column)", False,
         {"m": [[2, 1j, 0, 0], [-1j, 3, 0, 0], [0, 0, 4, -1j], [0, 0, 1j, 5]], "dtype": "complex128"}),
    ]


def observed(p):
    import numpy as np
    from scipy.linalg import sqrtm

    dt = np.dtype(p.get("dtype", "complex128"))
    a = np.array(p["m"], dtype=dt)
    original = a.copy()
    if p.get("disp", True) is False:
        res = sqrtm(a, disp=False)
        root = res[0] if isinstance(res, tuple) else res
    else:
        root = sqrtm(a)
    c_dt = np.complex128 if np.iscomplexobj(original) else np.float64
    r64 = root.astype(c_dt)
    a64 = original.astype(c_dt)
    err = float(np.max(np.abs(r64 @ r64 - a64)))
    if dt in (np.dtype("float32"), np.dtype("complex64")) and err <= 1e-4:
        return 0.0
    return err


def expected(p):
    return 0.0


def same(a, b):
    return abs(a - b) <= 1e-8
