"""scipy.signal.zpk2tf (and zpk2ss, which calls it) casts k[i] to int64 when z is 2-D."""


def cases():
    return [
        ("2-D z, scalar gain 2.5", True,
         {"z": [[1.0, 2.0], [0.0, -1.0]], "p": [3.0, 4.0], "k": 2.5, "fn": "zpk2tf"}),
        ("2-D z, gain 0.5 truncates to zero", True,
         {"z": [[1.0, 2.0], [0.0, -1.0]], "p": [3.0, 4.0], "k": 0.5, "fn": "zpk2tf"}),
        ("2-D z, negative fractional gain -1.75", True,
         {"z": [[2.0, -3.0], [1.0, 0.0]], "p": [0.5, -0.5], "k": -1.75, "fn": "zpk2tf"}),
        ("2-D z, 1-D array gain [2.5, 1.0]", True,
         {"z": [[1.0, 2.0], [0.0, -1.0]], "p": [3.0, 4.0], "k": [2.5, 1.0], "fn": "zpk2tf"}),
        ("zpk2ss with 2-D z, gain 2.5", True,
         {"z": [[1.0, 2.0], [0.0, -1.0]], "p": [3.0, 4.0], "k": 2.5, "fn": "zpk2ss"}),
        ("1-D z, gain 2.5", False,
         {"z": [1.0, 2.0], "p": [3.0, 4.0], "k": 2.5, "fn": "zpk2tf"}),
        ("2-D z, integer gain 3", False,
         {"z": [[1.0, 2.0], [0.0, -1.0]], "p": [3.0, 4.0], "k": 3, "fn": "zpk2tf"}),
        ("2-D z, integer-valued float gain 2.0", False,
         {"z": [[1.0, 2.0], [0.0, -1.0]], "p": [3.0, 4.0], "k": 2.0, "fn": "zpk2tf"}),
    ]


def _poly(roots):
    # Coefficients of prod(x - r) for each root r, highest power first.
    coeffs = [1.0]
    for r in roots:
        nxt = [0.0] * (len(coeffs) + 1)
        for i, c in enumerate(coeffs):
            nxt[i] += c
            nxt[i + 1] -= c * r
        coeffs = nxt
    return coeffs


def _normalize_k(k, nrows):
    if isinstance(k, list):
        return [float(v) for v in k] * nrows if len(k) == 1 else [float(v) for v in k]
    return [float(k)] * nrows


def observed(p):
    import numpy as np
    from scipy.signal import zpk2tf, zpk2ss
    z = np.array(p["z"], dtype=p.get("dtype", "float64"))
    p_ = np.array(p["p"], dtype=p.get("dtype", "float64"))
    k = np.array(p["k"]) if isinstance(p["k"], list) else p["k"]
    if p.get("fn", "zpk2tf") == "zpk2ss":
        _, _, _, d = zpk2ss(z, p_, k)
        return {"d": [float(v) for v in np.atleast_1d(d).ravel().tolist()]}
    b, a = zpk2tf(z, p_, k)
    b = np.atleast_2d(b)
    return {"b": [[float(v) for v in row] for row in b.tolist()],
            "a": [float(v) for v in np.atleast_1d(a).tolist()]}


def expected(p):
    # zpk2tf returns k * prod(x - z_i) / prod(x - p_i); for equal-degree MIMO
    # zpk2ss, the feedthrough matrix D equals the leading coefficient of each b row (k_i).
    z = p["z"]
    rows = z if isinstance(z[0], list) else [z]
    ks = _normalize_k(p["k"], len(rows))
    if p.get("fn", "zpk2tf") == "zpk2ss":
        return {"d": ks}
    b = [[k * c for c in _poly(row)] for row, k in zip(rows, ks)]
    a = _poly(p["p"])
    return {"b": b, "a": a}


def same(x, y):
    def close(u, v):
        return abs(u - v) <= 1e-5 * max(1.0, abs(u), abs(v))
    # 1e-5 tolerance accommodates float32 inputs tested in rule.py.
    if set(x.keys()) != set(y.keys()):
        return False
    if "d" in x:
        return len(x["d"]) == len(y["d"]) and all(close(u, v) for u, v in zip(x["d"], y["d"]))
    if len(x["b"]) != len(y["b"]) or len(x["a"]) != len(y["a"]):
        return False
    for rx, ry in zip(x["b"], y["b"]):
        if len(rx) != len(ry) or not all(close(u, v) for u, v in zip(rx, ry)):
            return False
    return all(close(u, v) for u, v in zip(x["a"], y["a"]))
