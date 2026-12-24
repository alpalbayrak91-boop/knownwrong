"""from_spmatrix drops or shifts nonzeros after an explicit zero in any column."""


def cases():
    issue_rows = [0, 1, 1, 2, 2, 3, 3]
    issue_cols = [0, 1, 2, 0, 2, 0, 1]
    return [
        ("issue example, explicit leading zero in coo", True,
         {"shape": [4, 3], "rows": issue_rows, "cols": issue_cols,
          "vals": [0.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0], "format": "coo"}),
        ("explicit zero in non-first column in csr", True,
         {"shape": [3, 2], "rows": [0, 2], "cols": [1, 1],
          "vals": [0.0, 5.0], "format": "csr"}),
        ("explicit zero in middle of column in csc", True,
         {"shape": [3, 2], "rows": [0, 1, 2], "cols": [0, 0, 0],
          "vals": [5.0, 0.0, -7.5], "format": "csc"}),
        ("same issue matrix with zero left implicit", False,
         {"shape": [4, 3], "rows": [1, 1, 2, 2, 3, 3],
          "cols": [1, 2, 0, 2, 0, 1],
          "vals": [1.0, 1.0, 1.0, 1.0, 1.0, 1.0], "format": "coo"}),
        ("trailing explicit zero after nonzero in same column", False,
         {"shape": [3, 2], "rows": [0, 2], "cols": [0, 0],
          "vals": [5.0, 0.0], "format": "csc"}),
        ("explicit zero in one column, nonzero only in another", False,
         {"shape": [3, 2], "rows": [0, 1], "cols": [0, 1],
          "vals": [0.0, 5.0], "format": "csr"}),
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
    elif p["format"] == "lil":
        matrix = matrix.tolil()
    elif p["format"] == "dok":
        matrix = matrix.todok()
    elif p["format"] == "bsr":
        matrix = matrix.tobsr()
    if p.get("target", "df") == "array" and p["shape"][1] == 1:
        arr = pd.arrays.SparseArray.from_spmatrix(matrix)
        return [[float(v)] for v in arr.to_dense().tolist()]
    frame = pd.DataFrame.sparse.from_spmatrix(matrix)
    return [[float(value) for value in row] for row in frame.sparse.to_dense().to_numpy().tolist()]


def expected(p):
    nrows, ncols = p["shape"]
    dense = [[0.0] * ncols for _ in range(nrows)]
    for row, col, value in zip(p["rows"], p["cols"], p["vals"]):
        dense[row][col] += float(value)
    return dense
