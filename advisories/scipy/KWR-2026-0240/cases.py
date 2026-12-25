"""csc/csr/bsr matrix/array argmin/argmax return wrong flat indices with axis=None."""


def cases():
    full_2x3_rows = [0, 0, 0, 1, 1, 1]
    full_2x3_cols = [0, 1, 2, 0, 1, 2]
    return [
        ("csc_matrix argmin, full 2x2, positive minimum off diagonal", True,
         {"fmt": "csc_matrix", "rows": [0, 0, 1, 1], "cols": [0, 1, 0, 1],
          "data": [1.0, 0.1, 1.0, 1.0], "shape": [2, 2], "op": "argmin"}),
        ("csc_matrix argmin, full 2x3, positive minimum at row 1 col 0", True,
         {"fmt": "csc_matrix", "rows": full_2x3_rows, "cols": full_2x3_cols,
          "data": [4.0, 3.0, 5.0, 2.0, 6.0, 7.0], "shape": [2, 3], "op": "argmin"}),
        ("csc_matrix argmax, full 2x3, negative maximum at row 1 col 0", True,
         {"fmt": "csc_matrix", "rows": full_2x3_rows, "cols": full_2x3_cols,
          "data": [-4.0, -3.0, -5.0, -2.0, -6.0, -7.0], "shape": [2, 3], "op": "argmax"}),
        ("csr_matrix argmin, sparse tie picks column-major first", True,
         {"fmt": "csr_matrix", "rows": [0, 1], "cols": [1, 0],
          "data": [-2.0, -2.0], "shape": [2, 2], "op": "argmin"}),
        ("csc_matrix argmin, full but unique negative minimum", False,
         {"fmt": "csc_matrix", "rows": [0, 0, 1, 1], "cols": [0, 1, 0, 1],
          "data": [1.0, -0.1, 1.0, 1.0], "shape": [2, 2], "op": "argmin"}),
        ("csc_matrix argmax, full but unique positive maximum", False,
         {"fmt": "csc_matrix", "rows": full_2x3_rows, "cols": full_2x3_cols,
          "data": [-4.0, -3.0, -5.0, 2.0, -6.0, -7.0], "shape": [2, 3], "op": "argmax"}),
        ("csc_matrix argmin, not full, implicit zero is unique minimum", False,
         {"fmt": "csc_matrix", "rows": [0, 1], "cols": [0, 1], "data": [5.0, 3.0],
          "shape": [2, 3], "op": "argmin"}),
    ]


def expected(p):
    nrows, ncols = p["shape"]
    dense = [0.0] * (nrows * ncols)
    for r, c, value in zip(p["rows"], p["cols"], p["data"]):
        dense[r * ncols + c] = value
    best = 0
    for i in range(1, len(dense)):
        better = dense[i] < dense[best] if p["op"] == "argmin" else dense[i] > dense[best]
        if better:
            best = i
    return best


def observed(p):
    import scipy.sparse as sp
    coo = sp.coo_matrix((p["data"], (p["rows"], p["cols"])), shape=tuple(p["shape"]))
    fmt = p.get("fmt", "csc_matrix")
    if fmt == "csr_matrix":
        m = coo.tocsr()
    elif fmt == "csc_array":
        m = sp.csc_array(coo)
    elif fmt == "csr_array":
        m = sp.csr_array(coo)
    else:
        m = coo.tocsc()
    return int(getattr(m, p["op"])())
