"""scipy.linalg.sqrtm can return a matrix whose square is not the complex input."""
import cmath


def cases():
    return [
        ("issue reproducer", True,
         {"m": [[1, 0, 0], [0, 1, -1j], [0, 1j, 2]]}),
        ("conjugated off-diagonal entries", True,
         {"m": [[1, 0, 0], [0, 1, 1j], [0, -1j, 2]]}),
        ("same block structure scaled by two", True,
         {"m": [[2, 0, 0], [0, 2, -2j], [0, 2j, 4]]}),
        ("real dtype with the same block structure", False,
         {"m": [[1.0, 0.0, 0.0], [0.0, 1.0, -1.0], [0.0, 1.0, 2.0]]}),
        ("complex 2x2 block without an isolated diagonal entry", False,
         {"m": [[1, -1j], [1j, 2]]}),
        ("fully coupled complex matrix without an isolated entry", False,
         {"m": [[2, 1j, 0], [-1j, 3, 1], [0, 1, 4]]}),
    ]


def observed(p):
    import numpy as np
    from scipy.linalg import sqrtm

    a = np.array(p["m"])
    original = a.copy()  # Preserve A even if an affected release overwrites its input.
    root = sqrtm(a)
    residual = root @ root - original
    return float(np.max(np.abs(residual)))


def expected(p):
    # The documented rule is "sqrtm(A).dot(sqrtm(A)) == A".  Consequently,
    # every entry of S @ S - A, and hence its maximum absolute value, is zero
    # for a correct square root.  This holds whichever valid square root is returned.
    return 0.0


def same(a, b):
    # The expected residual is zero, so use an absolute round-off tolerance
    # rather than a relative comparison against zero.
    return abs(a - b) <= 1e-8
