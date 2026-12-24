"""Complex input to scipy.fft.dct, dst, idct, idst and their n-dimensional forms ignores an explicit orthogonalize.

For real input orthogonalize defaults to norm == 'ortho'; an explicit value switches the endpoint weights on or off. For
complex input the real and imaginary parts are transformed separately without passing orthogonalize on, so the default
is used: explicit orthogonalize=False with norm='ortho' still gets the weights, and explicit orthogonalize=True with any
other norm does not get them.
"""
import math

SQRT2 = math.sqrt(2.0)


def cases():
    x = [1.0, -2.0, 0.5, 3.0]
    return [
        ("DCT-I, complex, ortho, orthogonalize=False", True,
         {"func": "dct", "type": 1, "x": x, "complex": True, "norm": "ortho", "orthogonalize": False}),
        ("DCT-II, complex, ortho, orthogonalize=False", True,
         {"func": "dct", "type": 2, "x": x, "complex": True, "norm": "ortho", "orthogonalize": False}),
        ("DCT-III, complex, ortho, orthogonalize=False", True,
         {"func": "dct", "type": 3, "x": x, "complex": True, "norm": "ortho", "orthogonalize": False}),
        ("DST-II, complex, ortho, orthogonalize=False", True,
         {"func": "dst", "type": 2, "x": x, "complex": True, "norm": "ortho", "orthogonalize": False}),
        ("DST-III, complex, ortho, orthogonalize=False", True,
         {"func": "dst", "type": 3, "x": x, "complex": True, "norm": "ortho", "orthogonalize": False}),
        ("DCT-II, complex, default norm, orthogonalize=True", True,
         {"func": "dct", "type": 2, "x": x, "complex": True, "norm": None, "orthogonalize": True}),
        ("inverse DST-II, complex, ortho, orthogonalize=False", True,
         {"func": "idst", "type": 2, "x": x, "complex": True, "norm": "ortho", "orthogonalize": False}),
        ("2-D DCT-II, complex, ortho, orthogonalize=False", True,
         {"func": "dctn", "type": 2, "x": [x, x[::-1], [0.0, 1.0, 2.0, 4.0]], "complex": True, "norm": "ortho",
          "orthogonalize": False}),
        ("DCT-I, real dtype near miss", False,
         {"func": "dct", "type": 1, "x": x, "complex": False, "norm": "ortho", "orthogonalize": False}),
        ("DST-II, real dtype near miss", False,
         {"func": "dst", "type": 2, "x": x, "complex": False, "norm": "ortho", "orthogonalize": False}),
        ("DCT-II, orthogonalize=True with ortho near miss", False,
         {"func": "dct", "type": 2, "x": x, "complex": True, "norm": "ortho", "orthogonalize": True}),
        ("DST-III, norm=None with orthogonalize=False near miss", False,
         {"func": "dst", "type": 3, "x": x, "complex": True, "norm": None, "orthogonalize": False}),
        ("DCT-II, orthogonalize left at its default near miss", False,
         {"func": "dct", "type": 2, "x": x, "complex": True, "norm": "ortho", "orthogonalize": None}),
        ("DCT-IV, which has no endpoint weights, near miss", False,
         {"func": "dct", "type": 4, "x": x, "complex": True, "norm": "ortho", "orthogonalize": False}),
    ]


def _matrix(func, t, N, norm, orth):
    """Matrix M (list of rows) with transform(x) = M x, from the definitions in the scipy.fft documentation."""
    pi = math.pi
    M = [[0.0] * N for _ in range(N)]
    for k in range(N):
        for n in range(N):
            if func == "dct":
                if t == 1:
                    v = 1.0 if n == 0 else (float((-1) ** k) if n == N - 1 else 2 * math.cos(pi * k * n / (N - 1)))
                elif t == 2:
                    v = 2 * math.cos(pi * k * (2 * n + 1) / (2 * N))
                elif t == 3:
                    v = 1.0 if n == 0 else 2 * math.cos(pi * n * (2 * k + 1) / (2 * N))
                else:
                    v = 2 * math.cos(pi * (2 * k + 1) * (2 * n + 1) / (4 * N))
            else:
                if t == 1:
                    v = 2 * math.sin(pi * (k + 1) * (n + 1) / (N + 1))
                elif t == 2:
                    v = 2 * math.sin(pi * (k + 1) * (2 * n + 1) / (2 * N))
                elif t == 3:
                    v = float((-1) ** k) if n == N - 1 else 2 * math.sin(pi * (n + 1) * (2 * k + 1) / (2 * N))
                else:
                    v = 2 * math.sin(pi * (2 * k + 1) * (2 * n + 1) / (4 * N))
            M[k][n] = v
    # endpoint weights of the orthogonalized variants (they exist for DCT 1-3 and DST 2-3 only)
    pre, post = [1.0] * N, [1.0] * N
    if orth:
        if func == "dct" and t == 1:
            pre[0] = pre[-1] = SQRT2
            post[0] = post[-1] = 1 / SQRT2
        elif func == "dct" and t == 2:
            post[0] = 1 / SQRT2
        elif func == "dct" and t == 3:
            pre[0] = SQRT2
        elif func == "dst" and t == 2:
            post[-1] = 1 / SQRT2
        elif func == "dst" and t == 3:
            pre[-1] = SQRT2
    base = N - 1 if (func == "dct" and t == 1) else (N + 1 if (func == "dst" and t == 1) else N)
    scale = {None: 1.0, "backward": 1.0, "ortho": 1 / math.sqrt(2 * base), "forward": 1 / (2.0 * base)}[norm]
    return [[scale * post[k] * M[k][n] * pre[n] for n in range(N)] for k in range(N)]


def _solve(M, b):
    """Solve M x = b for a real vector b (Gaussian elimination with partial pivoting)."""
    N = len(b)
    A = [row[:] + [b[i]] for i, row in enumerate(M)]
    for c in range(N):
        p = max(range(c, N), key=lambda r: abs(A[r][c]))
        A[c], A[p] = A[p], A[c]
        for r in range(c + 1, N):
            f = A[r][c] / A[c][c]
            for j in range(c, N + 1):
                A[r][j] -= f * A[c][j]
    x = [0.0] * N
    for r in range(N - 1, -1, -1):
        x[r] = (A[r][N] - sum(A[r][j] * x[j] for j in range(r + 1, N))) / A[r][r]
    return x


def _apply_1d(p, vec):
    """One transform of a list of complex numbers."""
    base = p["func"].lstrip("i").rstrip("n")                   # dct or dst
    inverse = p["func"].startswith("i")
    # explicit orthogonalize wins; the default is orthogonalize = (norm == 'ortho')
    orth = (p["norm"] == "ortho") if p["orthogonalize"] is None else p["orthogonalize"]
    M = _matrix(base, p["type"], len(vec), p["norm"], orth)
    if not inverse:
        return [sum(M[k][n] * vec[n] for n in range(len(vec))) for k in range(len(vec))]
    re, im = _solve(M, [complex(v).real for v in vec]), _solve(M, [complex(v).imag for v in vec])
    return [complex(a, b) for a, b in zip(re, im)]


def _values(p):
    """The input as nested lists of complex numbers; a complex input without x_imag has a zero imaginary part."""
    def pair(a, b):
        if isinstance(a, list):
            return [pair(u, v) for u, v in zip(a, b)]
        return complex(a, b)

    imag = p.get("x_imag")
    if imag is None:
        imag = _zeros(p["x"])
    return pair(p["x"], imag)


def _zeros(x):
    return [_zeros(v) for v in x] if isinstance(x, list) else 0.0


def expected(p):
    x = _values(p)
    nd = p["func"].endswith("n")
    if not nd:
        axis = p.get("axis", -1)
        if isinstance(x[0], list):                      # 2-D input, transformed along one axis
            if axis in (-1, 1):
                out = [_apply_1d(p, list(row)) for row in x]
            else:
                cols = [_apply_1d(p, [row[j] for row in x]) for j in range(len(x[0]))]
                out = [[cols[j][i] for j in range(len(cols))] for i in range(len(x))]
        else:
            out = _apply_1d(p, list(x))
    else:
        rows = [_apply_1d(p, list(row)) for row in x]                      # along axis 1
        cols = [_apply_1d(p, [rows[i][j] for i in range(len(rows))]) for j in range(len(rows[0]))]
        out = [[cols[j][i] for j in range(len(cols))] for i in range(len(rows))]
    return _shape(out, p)


def _shape(out, p):
    """Real input gives real output."""
    if p["complex"]:
        return out
    if out and isinstance(out[0], list):
        return [[v.real for v in row] for row in out]
    return [v.real for v in out]


def observed(p):
    import numpy as np
    from scipy import fft

    x = np.array(p["x"], dtype=float)
    if p["complex"]:
        imag = p.get("x_imag")
        x = x + 1j * (np.zeros_like(x) if imag is None else np.array(imag, dtype=float))
    fn = getattr(fft, p["func"])
    kw = {"type": p["type"], "norm": p["norm"]}
    if p["orthogonalize"] is not None:
        kw["orthogonalize"] = p["orthogonalize"]
    if not p["func"].endswith("n") and x.ndim == 2:
        kw["axis"] = p.get("axis", -1)
    y = fn(x, **kw)
    return y.tolist()


def same(a, b):
    if isinstance(a, list):
        return isinstance(b, list) and len(a) == len(b) and all(same(u, v) for u, v in zip(a, b))
    a, b = complex(a), complex(b)
    return abs(a - b) <= 1e-9 * (1.0 + abs(b))
