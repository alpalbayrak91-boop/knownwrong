"""scipy.linalg.bandwidth exits its upper-band scan after row 0 whenever row 0 has a nonzero at c > 0.
For F-contiguous arrays it scans the transpose and swaps the result, affecting lower bandwidth."""


def cases():
    issue = [
        [1, 1, 0, 0, 0, 0, 0, 0],
        [1, 0, 0, 0, 0, 0, 0, 0],
        [0, 0, 0, 0, 0, 0, 0, 0],
        [0, 0, 0, 0, 0, 0, 0, 0],
        [0, 0, 0, 0, 0, 0, 0, 0],
        [0, 0, 0, 0, 0, 1, 1, 1],
        [0, 0, 0, 0, 0, 1, 0, 0],
        [0, 0, 0, 0, 0, 1, 0, 0],
    ]
    return [
        ("issue repro, C order", True, {"rows": issue, "order": "C", "dtype": "int64"}),
        ("issue repro, F order", True, {"rows": issue, "order": "F", "dtype": "int64"}),
        ("rectangular 6x4, C order, float64", True, {"rows": [
            [1, 1, 0, 0],
            [0, 1, 0, 1],
            [0, 0, 1, 0],
            [0, 0, 0, 1],
            [0, 0, 0, 0],
            [0, 0, 0, 0],
        ], "order": "C", "dtype": "float64"}),
        ("non-contiguous strided slice, complex128", True, {"rows": [
            [0, 1, 0, 0],
            [0, 0, 0, 1],
            [0, 0, 0, 0],
            [0, 0, 0, 0],
        ], "order": "NC", "dtype": "complex128"}),
        ("bool 4x4, C order", True, {"rows": [
            [0, 1, 0, 0],
            [0, 0, 0, 1],
            [0, 0, 0, 0],
            [0, 0, 0, 0],
        ], "order": "C", "dtype": "bool"}),
        ("late wide superdiagonal, row 0 has none", False, {"rows": [
            [0, 0, 0, 0, 0],
            [0, 1, 0, 0, 0],
            [0, 0, 1, 1, 1],
            [0, 0, 0, 1, 0],
            [0, 0, 0, 0, 1],
        ], "order": "C", "dtype": "float64"}),
        ("upper triangular, widest in first row", False, {"rows": [
            [1, 1, 1, 1],
            [0, 1, 1, 0],
            [0, 0, 1, 0],
            [0, 0, 0, 1],
        ], "order": "C", "dtype": "float64"}),
        ("tridiagonal", False, {"rows": [
            [1, 1, 0, 0],
            [1, 1, 1, 0],
            [0, 1, 1, 1],
            [0, 0, 1, 1],
        ], "order": "C", "dtype": "float32"}),
        ("diagonal only", False, {"rows": [
            [1, 0, 0, 0],
            [0, 1, 0, 0],
            [0, 0, 1, 0],
            [0, 0, 0, 1],
        ], "order": "C", "dtype": "int32"}),
    ]


def observed(p):
    import numpy as np
    from scipy.linalg import bandwidth

    rows = p["rows"]
    dtype = p.get("dtype", "float64")
    order = p.get("order", "C")
    if order == "NC":
        base = np.asarray(rows, dtype=dtype, order="C")
        padded = np.zeros((base.shape[0] * 2, base.shape[1] * 2), dtype=dtype)
        padded[::2, ::2] = base
        a = padded[::2, ::2]
    else:
        a = np.asarray(rows, dtype=dtype, order=order)
    lower, upper = bandwidth(a)
    return [int(lower), int(upper)]


def expected(p):
    lower = 0
    upper = 0
    for r, row in enumerate(p["rows"]):
        for c, value in enumerate(row):
            if value != 0:
                lower = max(lower, r - c)
                upper = max(upper, c - r)
    return [lower, upper]
