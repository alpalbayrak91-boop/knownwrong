"""MatrixSymbol reverse slices with out-of-range positive starts are not clipped like Python lists."""


def cases():
    return [
        ("4x4, 5:0:-1 both axes", True, {"n": 4, "rows": [5, 0, -1], "cols": [5, 0, -1]}),
        ("4x4, 6::-1 both axes", True, {"n": 4, "rows": [6, None, -1], "cols": [6, None, -1]}),
        ("3x3, 4:0:-1 rows only", True, {"n": 3, "rows": [4, 0, -1], "cols": [None, None, 1]}),
        ("4x4, in-range 3:0:-1", False, {"n": 4, "rows": [3, 0, -1], "cols": [3, 0, -1]}),
        ("4x4, positive step 0:2", False, {"n": 4, "rows": [0, 2, 1], "cols": [0, 2, 1]}),
        ("4x4, positive step 1:4", False, {"n": 4, "rows": [1, 4, 1], "cols": [1, 4, 1]}),
    ]


def observed(p):
    from sympy import MatrixSymbol
    A = MatrixSymbol("A", p["n"], p["n"])
    r, c = p["rows"], p["cols"]
    S = A[slice(r[0], r[1], r[2]), slice(c[0], c[1], c[2])]
    return [int(S.shape[0]), int(S.shape[1])]


def expected(p):
    # Python's documented slice semantics: indices are clipped to the sequence length
    # (slice.indices(n) implements exactly the rule used by list.__getitem__).
    n = p["n"]
    r, c = p["rows"], p["cols"]
    rows = range(*slice(r[0], r[1], r[2]).indices(n))
    cols = range(*slice(c[0], c[1], c[2]).indices(n))
    return [len(rows), len(cols)]
