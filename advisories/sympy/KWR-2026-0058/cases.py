"""MatrixExpr / MatrixSlice slicing fails to clip reverse bounds and truncates non-unit stride lengths."""


def cases():
    return [
        ("4x4, 5:0:-1 both axes", True, {"n": 4, "rows": [5, 0, -1], "cols": [5, 0, -1]}),
        ("4x4, 4:0:-1 start==n", True, {"n": 4, "rows": [4, 0, -1], "cols": [0, 4, 1]}),
        ("4x4, 3:-6:-1 stop<-n-1", True, {"n": 4, "rows": [3, -6, -1], "cols": [0, 4, 1]}),
        ("4x4, 1:4:2 non-unit stride", True, {"n": 4, "rows": [1, 4, 2], "cols": [0, 4, 1]}),
        ("4x4, 3:0:-2 reverse non-unit stride", True, {"n": 4, "rows": [3, 0, -2], "cols": [0, 4, 1]}),
        ("4x4, in-range 3:0:-1", False, {"n": 4, "rows": [3, 0, -1], "cols": [3, 0, -1]}),
        ("4x4, positive step 0:4:2 divisible", False, {"n": 4, "rows": [0, 4, 2], "cols": [0, 4, 1]}),
        ("4x4, positive step 1:4:1", False, {"n": 4, "rows": [1, 4, 1], "cols": [1, 4, 1]}),
    ]


def observed(p):
    from sympy import MatrixSymbol

    A = MatrixSymbol("A", p["n"], p["n"])
    r, c = p["rows"], p["cols"]
    S = A[slice(r[0], r[1], r[2]), slice(c[0], c[1], c[2])]
    return [int(S.shape[0]), int(S.shape[1])]


def expected(p):
    # Python's documented slice semantics via slice.indices(n).
    n = p["n"]
    r, c = p["rows"], p["cols"]
    rows = range(*slice(r[0], r[1], r[2]).indices(n))
    cols = range(*slice(c[0], c[1], c[2]).indices(n))
    return [len(rows), len(cols)]
