"""dia_matrix.diagonal() drops trailing zeros when DIA storage is too narrow."""


def cases():
    return [
        ("2x4, k=0, one stored column", True,
         {"rows": [[1, 0, 0, 0], [0, 0, 0, 0]], "k": 0}),
        ("3x5, k=0, two stored columns", True,
         {"rows": [[1, 0, 0, 0, 0], [0, 2, 0, 0, 0],
                   [0, 0, 0, 0, 0]], "k": 0}),
        ("2x4, k=1, storage ends before the diagonal", True,
         {"rows": [[1, 2, 0, 0], [0, 0, 0, 0]], "k": 1}),
        ("2x4, k=0, an off-diagonal nonzero widens storage enough", False,
         {"rows": [[1, 5, 0, 0], [0, 0, 0, 0]], "k": 0}),
        ("3x5, k=0, an off-diagonal nonzero widens storage enough", False,
         {"rows": [[1, 0, 4, 0, 0], [0, 2, 0, 0, 0],
                   [0, 0, 0, 0, 0]], "k": 0}),
        ("2x4, k=1, an off-diagonal nonzero widens storage enough", False,
         {"rows": [[1, 2, 4, 0], [0, 0, 0, 0]], "k": 1}),
    ]


def observed(p):
    from scipy.sparse import dia_matrix
    return dia_matrix(p["rows"]).diagonal(p["k"]).tolist()


def expected(p):
    # diagonal(k) returns the kth diagonal: A[i, i + k] for every valid i.
    # Unstored sparse entries are zero, so narrow internal storage must not
    # shorten the result or omit the diagonal's trailing zeros.
    rows = p["rows"]
    k = p["k"]
    nrows = len(rows)
    ncols = len(rows[0])
    out = []
    for i in range(nrows):
        j = i + k
        if 0 <= j < ncols:
            out.append(rows[i][j])
    return out
