"""csc_matrix.argmin/argmax confuse CSC data order with row-major flat indices on full matrices."""


def cases():
    full_2x3_rows = [0, 0, 0, 1, 1, 1]
    full_2x3_cols = [0, 1, 2, 0, 1, 2]
    return [
        ("argmin, full 2x2, positive minimum off diagonal", True,
         {"rows": [0, 0, 1, 1], "cols": [0, 1, 0, 1],
          "data": [1.0, 0.1, 1.0, 1.0], "shape": [2, 2], "op": "argmin"}),
        ("argmin, full 2x3, positive minimum at row 1 col 0", True,
         {"rows": full_2x3_rows, "cols": full_2x3_cols,
          "data": [4.0, 3.0, 5.0, 2.0, 6.0, 7.0], "shape": [2, 3], "op": "argmin"}),
        ("argmax, full 2x3, negative maximum at row 1 col 0", True,
         {"rows": full_2x3_rows, "cols": full_2x3_cols,
          "data": [-4.0, -3.0, -5.0, -2.0, -6.0, -7.0], "shape": [2, 3], "op": "argmax"}),
        ("argmin, full but negative minimum takes early exit", False,
         {"rows": [0, 0, 1, 1], "cols": [0, 1, 0, 1],
          "data": [1.0, -0.1, 1.0, 1.0], "shape": [2, 2], "op": "argmin"}),
        ("argmax, full but positive maximum takes early exit", False,
         {"rows": full_2x3_rows, "cols": full_2x3_cols,
          "data": [-4.0, -3.0, -5.0, 2.0, -6.0, -7.0], "shape": [2, 3], "op": "argmax"}),
        ("argmin, not full, implicit zero is the minimum", False,
         {"rows": [0, 1], "cols": [0, 1], "data": [5.0, 3.0],
          "shape": [2, 3], "op": "argmin"}),
        ("argmin, full and data offset equals flat index", False,
         {"rows": [0, 0, 1, 1], "cols": [0, 1, 0, 1],
          "data": [0.1, 1.0, 1.0, 1.0], "shape": [2, 2], "op": "argmin"}),
    ]


def expected(p):
    # SciPy documents that "Implicit zero elements are taken into account" and,
    # for ties, "the index of the first occurrence is returned". With axis=None,
    # the result is the same flat row-major index as dense ndarray.argmin/argmax.
    nrows, ncols = p["shape"]
    dense = [0.0] * (nrows * ncols)
    for r, c, value in zip(p["rows"], p["cols"], p["data"]):
        dense[r * ncols + c] = value

    best = 0
    for i in range(1, len(dense)):
        if p["op"] == "argmin":
            better = dense[i] < dense[best]
        else:
            better = dense[i] > dense[best]
        if better:
            best = i
    return best


def observed(p):
    from scipy.sparse import coo_matrix
    matrix = coo_matrix(
        (p["data"], (p["rows"], p["cols"])), shape=tuple(p["shape"])
    ).tocsc()
    return int(getattr(matrix, p["op"])())
