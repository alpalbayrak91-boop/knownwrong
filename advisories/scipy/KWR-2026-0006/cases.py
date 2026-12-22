"""scipy.linalg.bandwidth can stop its band scan after row 0 too early."""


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
        ("issue repro, C order", True, {"rows": issue, "order": "C"}),
        ("issue repro, F order", True, {"rows": issue, "order": "F"}),
        ("row 0 has band 1 but row 2 has band 2", True, {"rows": [
            [1, 1, 0, 0, 0],
            [0, 1, 0, 0, 0],
            [0, 0, 1, 1, 1],
            [0, 0, 0, 1, 0],
            [0, 0, 0, 0, 1],
        ], "order": "C"}),
        ("row 0 has band 2 but row 2 has band 3", True, {"rows": [
            [1, 0, 1, 0, 0, 0],
            [0, 1, 0, 0, 0, 0],
            [0, 0, 1, 0, 0, 1],
            [0, 0, 0, 1, 0, 0],
            [0, 0, 0, 0, 1, 0],
            [0, 0, 0, 0, 0, 1],
        ], "order": "C"}),
        ("late wide superdiagonal, row 0 has none", False, {"rows": [
            [0, 0, 0, 0, 0],
            [0, 1, 0, 0, 0],
            [0, 0, 1, 1, 1],
            [0, 0, 0, 1, 0],
            [0, 0, 0, 0, 1],
        ], "order": "C"}),
        ("upper triangular, widest in first row", False, {"rows": [
            [1, 1, 1, 1],
            [0, 1, 1, 0],
            [0, 0, 1, 0],
            [0, 0, 0, 1],
        ], "order": "C"}),
        ("tridiagonal", False, {"rows": [
            [1, 1, 0, 0],
            [1, 1, 1, 0],
            [0, 1, 1, 1],
            [0, 0, 1, 1],
        ], "order": "C"}),
        ("diagonal only", False, {"rows": [
            [1, 0, 0, 0],
            [0, 1, 0, 0],
            [0, 0, 1, 0],
            [0, 0, 0, 1],
        ], "order": "C"}),
    ]


def observed(p):
    import numpy as np
    from scipy.linalg import bandwidth
    a = np.asarray(p["rows"], order=p["order"])
    lower, upper = bandwidth(a)
    return [int(lower), int(upper)]


def expected(p):
    # By definition, the bandwidths are the extreme nonzero offsets below and
    # above the diagonal. Starting both maxima at 0 handles empty triangles.
    lower = 0
    upper = 0
    for r, row in enumerate(p["rows"]):
        for c, value in enumerate(row):
            if value != 0:
                lower = max(lower, r - c)
                upper = max(upper, c - r)
    return [lower, upper]
