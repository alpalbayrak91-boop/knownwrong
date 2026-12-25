"""dia_matrix.diagonal() drops trailing zeros when DIA storage is too narrow."""


def cases():
    return [
        ("2x4, k=0, one stored column", True,
         {"rows": [[1, 0, 0, 0], [0, 0, 0, 0]], "k": 0, "dtype": "float64"}),
        ("3x5, k=0, two stored columns", True,
         {"rows": [[1, 0, 0, 0, 0], [0, 2, 0, 0, 0],
                   [0, 0, 0, 0, 0]], "k": 0, "dtype": "float64"}),
        ("2x4, k=1, storage ends before the diagonal", True,
         {"rows": [[1, 2, 0, 0], [0, 0, 0, 0]], "k": 1, "dtype": "int64"}),
        ("4x4, k=-1, negative offset also truncated", True,
         {"rows": [[0, 0, 0, 0], [1, 0, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0]],
          "k": -1, "dtype": "float64"}),
        ("2x4, k=0, an off-diagonal nonzero widens storage enough", False,
         {"rows": [[1, 5, 0, 0], [0, 0, 0, 0]], "k": 0, "dtype": "float64"}),
        ("3x5, k=0, an off-diagonal nonzero widens storage enough", False,
         {"rows": [[1, 0, 4, 0, 0], [0, 2, 0, 0, 0],
                   [0, 0, 0, 0, 0]], "k": 0, "dtype": "float64"}),
        ("2x4, k=1, an off-diagonal nonzero widens storage enough", False,
         {"rows": [[1, 2, 4, 0], [0, 0, 0, 0]], "k": 1, "dtype": "int64"}),
    ]


def observed(p):
    import numpy as np
    from scipy.sparse import dia_matrix
    arr = np.asarray(p["rows"], dtype=p.get("dtype", "float64"))
    return [float(v) for v in dia_matrix(arr).diagonal(p["k"]).tolist()]


def expected(p):
    rows = p["rows"]
    k = p["k"]
    nrows = len(rows)
    ncols = len(rows[0])
    out = []
    for i in range(nrows):
        j = i + k
        if 0 <= j < ncols:
            out.append(float(rows[i][j]))
    return out
