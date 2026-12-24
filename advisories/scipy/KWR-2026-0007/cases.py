"""scipy.signal.zpk2tf (and zpk2ss / ZerosPolesGain.to_tf / ZerosPolesGain.to_ss)
casts k[i] to int64 on SciPy 1.17.0 when z is 2-D."""


def cases():
    return [
        ("2-D z, scalar gain 2.5", True,
         {"z": [[1.0, 2.0], [0.0, -1.0]], "p": [3.0, 4.0], "k": 2.5, "fn": "zpk2tf"}),
        ("2-D z, gain 0.5 truncates to zero", True,
         {"z": [[1.0, 2.0], [0.0, -1.0]], "p": [3.0, 4.0], "k": 0.5, "fn": "zpk2tf"}),
        ("2-D empty-column zeros shape (2, 0)", True,
         {"z": [[], []], "p": [3.0, 4.0], "k": 2.5, "fn": "zpk2tf"}),
        ("2-D non-conjugate complex zeros", True,
         {"z": [[[1.0, 1.0], [2.0, 0.0]], [[0.0, 0.0], [-1.0, 2.0]]],
          "p": [3.0, 4.0], "k": 2.5, "fn": "zpk2tf", "dtype": "complex128"}),
        ("zpk2ss strictly proper 2-D z truncates C", True,
         {"z": [[1.0], [-1.0]], "p": [3.0, 4.0], "k": 2.5, "fn": "zpk2ss"}),
        ("ZerosPolesGain.to_tf with 2-D z", True,
         {"z": [[1.0, 2.0], [0.0, -1.0]], "p": [3.0, 4.0], "k": 2.5, "fn": "to_tf"}),
        ("ZerosPolesGain.to_ss with 2-D z", True,
         {"z": [[1.0], [-1.0]], "p": [3.0, 4.0], "k": 2.5, "fn": "to_ss"}),
        ("1-D z, gain 2.5", False,
         {"z": [1.0, 2.0], "p": [3.0, 4.0], "k": 2.5, "fn": "zpk2tf"}),
        ("2-D z, integer gain 3", False,
         {"z": [[1.0, 2.0], [0.0, -1.0]], "p": [3.0, 4.0], "k": 3, "fn": "zpk2tf"}),
        ("2-D z, integer-valued float gain 2.0", False,
         {"z": [[1.0, 2.0], [0.0, -1.0]], "p": [3.0, 4.0], "k": 2.0, "fn": "zpk2tf"}),
    ]


def _to_complex_scalar(v):
    if isinstance(v, list) and len(v) == 2:
        return complex(v[0], v[1])
    return complex(v, 0.0)


def _poly(roots):
    coeffs = [complex(1.0, 0.0)]
    for r in roots:
        rc = _to_complex_scalar(r)
        nxt = [complex(0.0, 0.0)] * (len(coeffs) + 1)
        for i, c in enumerate(coeffs):
            nxt[i] += c
            nxt[i + 1] -= c * rc
        coeffs = nxt
    return coeffs


def _normalize_k(k, nrows):
    if isinstance(k, list):
        return [float(v) for v in k] * nrows if len(k) == 1 else [float(v) for v in k]
    return [float(k)] * nrows


def _parse_z(z, dtype):
    # Represent 2-D z as list of rows; complex entries may be [re, im] pairs (3-D nested list for 2-D complex z).
    if not z:
        return False, []
    if not isinstance(z[0], list):
        return False, [[_to_complex_scalar(v) for v in z]]
    if z[0] and isinstance(z[0][0], list):
        return True, [[_to_complex_scalar(v) for v in row] for row in z]
    return True, [[_to_complex_scalar(v) for v in row] for row in z]


def _solve_linear(M, rhs):
    # Gaussian elimination for (s0*I - A) x = B[:, 0] in pure stdlib complex arithmetic.
    n = len(M)
    if n == 0:
        return []
    A = [[complex(M[i][j]) for j in range(n)] + [complex(rhs[i])] for i in range(n)]
    for col in range(n):
        piv = max(range(col, n), key=lambda r: abs(A[r][col]))
        A[col], A[piv] = A[piv], A[col]
        div = A[col][col]
        for j in range(col, n + 1):
            A[col][j] /= div
        for r in range(n):
            if r != col:
                fac = A[r][col]
                for j in range(col, n + 1):
                    A[r][j] -= fac * A[col][j]
    return [A[i][n] for i in range(n)]


def _pack_complex_rows(rows):
    return [[[float(v.real), float(v.imag)] for v in row] for row in rows]


def observed(p):
    import numpy as np
    from scipy.signal import zpk2tf, zpk2ss, ZerosPolesGain

    dt_name = p.get("dtype", "float64")
    dt = getattr(np, dt_name)
    is_2d, rows = _parse_z(p["z"], dt_name)
    if is_2d:
        z = np.empty((len(rows), len(rows[0])), dtype=dt)
        for i, row in enumerate(rows):
            for j, val in enumerate(row):
                z[i, j] = val if dt_name.startswith("complex") else val.real
    else:
        z = np.array([v if dt_name.startswith("complex") else v.real for v in rows[0]], dtype=dt)
    p_ = np.array(p["p"], dtype=np.float32 if dt_name in ("float32", "complex64") else np.float64)
    k = np.array(p["k"], dtype=np.float64) if isinstance(p["k"], list) else p["k"]
    fn = p.get("fn", "zpk2tf")
    if fn in ("zpk2ss", "to_ss"):
        if fn == "to_ss":
            ss = ZerosPolesGain(z, p_, k).to_ss()
            A, B, C, D = ss.A, ss.B, ss.C, ss.D
        else:
            A, B, C, D = zpk2ss(z, p_, k)
        s0 = 10.5
        n = A.shape[0]
        M = [[(s0 if i == j else 0.0) - complex(A[i, j]) for j in range(n)] for i in range(n)]
        b_vec = [complex(B[i, 0]) for i in range(n)] if n else []
        x_vec = _solve_linear(M, b_vec)
        C_2d = np.atleast_2d(C)
        D_2d = np.atleast_2d(D)
        h = [sum(complex(C_2d[r, j]) * x_vec[j] for j in range(n)) + complex(D_2d[r, 0])
             for r in range(C_2d.shape[0])]
        return {"h": [[float(v.real), float(v.imag)] for v in h]}
    if fn == "to_tf":
        tf = ZerosPolesGain(z, p_, k).to_tf()
        b, a = tf.num, tf.den
    else:
        b, a = zpk2tf(z, p_, k)
    b_2d = np.atleast_2d(b)
    return {
        "b": _pack_complex_rows([[complex(v) for v in row] for row in b_2d.tolist()]),
        "a": [[float(complex(v).real), float(complex(v).imag)] for v in np.atleast_1d(a).tolist()],
    }


def expected(p):
    dt_name = p.get("dtype", "float64")
    _, rows = _parse_z(p["z"], dt_name)
    ks = _normalize_k(p["k"], len(rows))
    a = _poly(p["p"])
    b = [[k * c for c in _poly(row)] for row, k in zip(rows, ks)]
    fn = p.get("fn", "zpk2tf")
    if fn in ("zpk2ss", "to_ss"):
        s0 = complex(10.5, 0.0)
        den_val = sum(c * (s0 ** (len(a) - 1 - i)) for i, c in enumerate(a))
        h = [sum(c * (s0 ** (len(row) - 1 - i)) for i, c in enumerate(row)) / den_val for row in b]
        return {"h": [[float(v.real), float(v.imag)] for v in h]}
    return {
        "b": _pack_complex_rows(b),
        "a": [[float(c.real), float(c.imag)] for c in a],
    }


def same(x, y):
    def close_pair(u, v):
        du = complex(u[0] - v[0], u[1] - v[1])
        scale = max(1.0, abs(complex(u[0], u[1])), abs(complex(v[0], v[1])))
        return abs(du) <= 1e-4 * scale

    if set(x.keys()) != set(y.keys()):
        return False
    if "h" in x:
        return len(x["h"]) == len(y["h"]) and all(close_pair(u, v) for u, v in zip(x["h"], y["h"]))
    if len(x["b"]) != len(y["b"]) or len(x["a"]) != len(y["a"]):
        return False
    for rx, ry in zip(x["b"], y["b"]):
        if len(rx) != len(ry) or not all(close_pair(u, v) for u, v in zip(rx, ry)):
            return False
    return all(close_pair(u, v) for u, v in zip(x["a"], y["a"]))
