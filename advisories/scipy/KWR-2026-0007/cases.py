"""scipy.signal.zpk2tf casts the gain k to int64 when z is 2-D, losing fractional/imaginary parts."""


def cases():
    return [
        ("2-D z, fractional gain 2.5", True, {"z": [[1.0, 2.0], [0.0, -1.0]], "p": [3.0, 4.0], "k": 2.5}),
        ("2-D z, imaginary gain 1j", True, {"z": [[1.0, 2.0], [0.0, -1.0]], "p": [3.0, 4.0], "k": "1j"}),
        ("2-D z, complex gain 1+2j", True, {"z": [[2.0, -3.0], [1.0, 0.0]], "p": [0.5, -0.5], "k": "1+2j"}),
        ("1-D z, fractional gain 2.5", False, {"z": [1.0, 2.0], "p": [3.0, 4.0], "k": 2.5}),
        ("1-D z, imaginary gain 1j", False, {"z": [1.0, 2.0], "p": [3.0, 4.0], "k": "1j"}),
        ("2-D z, integer gain 3", False, {"z": [[1.0, 2.0], [0.0, -1.0]], "p": [3.0, 4.0], "k": 3}),
    ]


def _poly(roots):
    # Coefficients of prod(x - r) for each root r, highest power first.
    coeffs = [1.0 + 0j]
    for r in roots:
        nxt = [0j] * (len(coeffs) + 1)
        for i, c in enumerate(coeffs):
            nxt[i] += c
            nxt[i + 1] -= c * r
        coeffs = nxt
    return coeffs


def _parse_k(k):
    if isinstance(k, str):
        return complex(k)
    return complex(k)


def observed(p):
    import numpy as np
    from scipy.signal import zpk2tf
    z = np.array(p["z"], dtype=float)
    p_ = np.array(p["p"], dtype=float)
    k = _parse_k(p["k"])
    b, a = zpk2tf(z, p_, k)
    b = np.atleast_2d(b)
    return {"b": [[complex(v) for v in row] for row in b.tolist()],
            "a": [complex(v) for v in np.atleast_1d(a).tolist()]}


def expected(p):
    # zpk2tf returns k * prod(x - z_i) / prod(x - p_i); compute both polynomials directly.
    z = p["z"]
    rows = z if isinstance(z[0], list) else [z]
    k = _parse_k(p["k"])
    b = [[k * c for c in _poly(row)] for row in rows]
    a = _poly(p["p"])
    return {"b": b, "a": a}


def same(x, y):
    def close(u, v):
        return abs(u - v) <= 1e-9 * max(1.0, abs(u), abs(v))
    if len(x["b"]) != len(y["b"]) or len(x["a"]) != len(y["a"]):
        return False
    for rx, ry in zip(x["b"], y["b"]):
        if len(rx) != len(ry) or not all(close(u, v) for u, v in zip(rx, ry)):
            return False
    return all(close(u, v) for u, v in zip(x["a"], y["a"]))
