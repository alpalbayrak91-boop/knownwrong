"""from_spmatrix misreads a sparse matrix whose first stored value is an explicit zero."""


def cases():
    issue_rows = [0, 1, 1, 2, 2, 3, 3]
    issue_cols = [0, 1, 2, 0, 2, 0, 1]
    return [
        # Issue #29814: CSC data starts with the explicit zero at (0, 0).
        ("issue example, explicit leading zero in coo", True,
         {"shape": [4, 3], "rows": issue_rows, "cols": issue_cols,
          "vals": [0.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0], "format": "coo"}),
        # Conversion to CSR preserves the explicit zero and does not avoid the bug.
        ("explicit leading zero in csr, distinct values", True,
         {"shape": [4, 3], "rows": issue_rows, "cols": issue_cols,
          "vals": [0.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0], "format": "csr"}),
        # The failure is not tied to positive values or to the COO/CSR formats.
        ("explicit leading zero in csc, signed values", True,
         {"shape": [4, 3], "rows": issue_rows, "cols": issue_cols,
          "vals": [0.0, -1.5, 2.5, -3.5, 4.5, -5.5, 6.5], "format": "csc"}),
        # Near miss: the same dense matrix as the issue, but zero is left implicit.
        ("same issue matrix with zero left implicit", False,
         {"shape": [4, 3], "rows": [1, 1, 2, 2, 3, 3],
          "cols": [1, 2, 0, 2, 0, 1],
          "vals": [1.0, 1.0, 1.0, 1.0, 1.0, 1.0], "format": "coo"}),
        # Near miss: retain the entry at (0, 0), but make the first value nonzero.
        ("same stored pattern with nonzero first value", False,
         {"shape": [4, 3], "rows": issue_rows, "cols": issue_cols,
          "vals": [2.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0], "format": "coo"}),
        # Near miss: distinct values and CSR storage are also correct without a stored zero.
        ("csr with zero left implicit", False,
         {"shape": [4, 3], "rows": [1, 1, 2, 2, 3, 3],
          "cols": [1, 2, 0, 2, 0, 1],
          "vals": [2.0, 3.0, 4.0, 5.0, 6.0, 7.0], "format": "csr"}),
    ]


def observed(p):
    import pandas as pd
    from scipy.sparse import coo_matrix

    matrix = coo_matrix(
        (p["vals"], (p["rows"], p["cols"])), shape=tuple(p["shape"])
    )
    if p["format"] == "csr":
        matrix = matrix.tocsr()
    elif p["format"] == "csc":
        matrix = matrix.tocsc()
    frame = pd.DataFrame.sparse.from_spmatrix(matrix)
    return [[float(value) for value in row] for row in frame.to_numpy().tolist()]


def expected(p):
    # from_spmatrix documents that it creates a DataFrame "from a scipy sparse
    # matrix". That matrix is defined by its stored triplets: each contributes v
    # at (row, col), unstored cells are zero, and an explicitly stored zero is
    # equivalent to leaving that cell unstored. Storage format cannot change it.
    nrows, ncols = p["shape"]
    dense = [[0.0] * ncols for _ in range(nrows)]
    for row, col, value in zip(p["rows"], p["cols"], p["vals"]):
        dense[row][col] += float(value)
    return dense
