"""Executable condition and workaround for KWR-2026-0060."""
import math


def sample(rng):
    api = rng.choice(["corr", "cov"])
    ddof = rng.choice([0, 1]) if api == "cov" else 1
    n = rng.randint(4, 7)

    kind = rng.choice([
        "self_complex", "two_complex", "pure_imag",
        "real", "const_imag", "one_real",
    ])
    if kind == "real":
        dtype = rng.choice(["float64", "complex128"])
        x = [float(rng.randint(-5, 5)) for _ in range(n)]
        y = [float(rng.randint(-5, 5)) for _ in range(n)]
        if len(set(x)) == 1:
            x[0] += 1.0
        if len(set(y)) == 1:
            y[0] += 1.0
        if dtype == "complex128":
            x = [complex(v, 0.0) for v in x]
            y = [complex(v, 0.0) for v in y]
    elif kind == "const_imag":
        dtype = rng.choice(["complex128", "complex64"])
        c1, c2 = float(rng.randint(-4, 4)), float(rng.randint(-4, 4))
        rx = [float(rng.randint(-5, 5)) for _ in range(n)]
        ry = [float(rng.randint(-5, 5)) for _ in range(n)]
        if len(set(rx)) == 1:
            rx[0] += 1.0
        if len(set(ry)) == 1:
            ry[0] += 1.0
        x = [complex(v, c1) for v in rx]
        y = [complex(v, c2) for v in ry]
    elif kind == "one_real":
        dtype = rng.choice(["complex128", "complex64"])
        rx = [float(rng.randint(-5, 5)) for _ in range(n)]
        ry = [float(rng.randint(-5, 5)) for _ in range(n)]
        iy = [float(rng.randint(-5, 5)) for _ in range(n)]
        if len(set(rx)) == 1:
            rx[0] += 1.0
        if len(set(ry)) == 1:
            ry[0] += 1.0
        if len(set(iy)) == 1:
            iy[0] += 1.0
        a = [complex(v, 0.0) for v in rx]
        b = [complex(r, i) for r, i in zip(ry, iy)]
        x, y = (a, b) if rng.random() < 0.5 else (b, a)
    elif kind == "pure_imag":
        dtype = rng.choice(["complex128", "complex64"])
        ix = [float(rng.randint(-5, 5)) for _ in range(n)]
        iy = [float(rng.randint(-5, 5)) for _ in range(n)]
        if len(set(ix)) == 1:
            ix[0] += 1.0
        if len(set(iy)) == 1:
            iy[0] += 1.0
        x = [complex(0.0, v) for v in ix]
        y = [complex(0.0, v) for v in iy]
    elif kind == "self_complex":
        dtype = rng.choice(["complex128", "complex64"])
        x = [complex(float(rng.randint(-5, 5)), float(rng.randint(-5, 5))) for _ in range(n)]
        if len(set(v.imag for v in x)) == 1:
            x[0] += 2j
        y = None
    else:
        dtype = rng.choice(["complex128", "complex64"])
        x = [complex(float(rng.randint(-5, 5)), float(rng.randint(-5, 5))) for _ in range(n)]
        y = [complex(float(rng.randint(-5, 5)), float(rng.randint(-5, 5))) for _ in range(n)]
        if len(set(x)) == 1:
            x[0] += 1 + 1j
        if len(set(y)) == 1:
            y[0] += 1 + 1j

    if n >= 5 and rng.random() < 0.25:
        idx = rng.randrange(n)
        x[idx] = None
        if y is not None and rng.random() < 0.5:
            y[(idx + 1) % n] = None
        # Ensure remaining valid pairs have non-zero variance.
        raw_y = x if y is None else y
        valid = [(a, b) for a, b in zip(x, raw_y) if a is not None and b is not None]
        if len(valid) < 3 or len(set(a for a, _ in valid)) == 1 or len(set(b for _, b in valid)) == 1:
            x[idx] = complex(1.0, 2.0) if dtype != "float64" else 1.0

    return {
        "api": api,
        "dtype": dtype,
        "ddof": ddof,
        "x": x,
        "y": y,
    }


def applies(p):
    raw_x = p["x"]
    raw_y = raw_x if p["y"] is None else p["y"]
    pairs = [(complex(a), complex(b)) for a, b in zip(raw_x, raw_y) if a is not None and b is not None]
    n = len(pairs)
    mx = sum(a for a, _ in pairs) / n
    my = sum(b for _, b in pairs) / n
    u = [a - mx for a, _ in pairs]
    v = [b - my for _, b in pairs]

    if p.get("api", "corr") == "cov":
        denom = float(n - p.get("ddof", 1))
    else:
        dx = sum(abs(a) ** 2 for a in u)
        dy = sum(abs(b) ** 2 for b in v)
        denom = math.sqrt(dx * dy)
    if denom == 0.0:
        return False

    r_part = sum(a.real * b.real for a, b in zip(u, v))
    i_part = sum(a.imag * b.imag for a, b in zip(u, v))
    cross_a = sum(a.real * b.imag for a, b in zip(u, v))
    cross_b = sum(a.imag * b.real for a, b in zip(u, v))

    # Real part differs under both conjugation conventions iff i_part != 0.
    if 2.0 * abs(i_part) / denom >= 1e-4:
        return True
    # Magnitude differs under both conventions iff |R-I + i(A+B)| != |R+I + i(A-B)|.
    m_wrong = math.hypot(r_part - i_part, cross_a + cross_b)
    m_right = math.hypot(r_part + i_part, cross_a - cross_b)
    return abs(m_wrong - m_right) / denom >= 1e-4


def workaround(p):
    import numpy as np
    import xarray as xr

    dt = getattr(np, p.get("dtype", "complex128"))
    x_vals = [np.nan if v is None else v for v in p["x"]]
    x = xr.DataArray(np.array(x_vals, dtype=dt), dims="t")
    if p["y"] is None:
        y = x
    else:
        y_vals = [np.nan if v is None else v for v in p["y"]]
        y = xr.DataArray(np.array(y_vals, dtype=dt), dims="t")

    valid = x.notnull() & y.notnull()
    xv = x.where(valid)
    yv = y.where(valid)
    u = xv - xv.mean("t")
    v = yv - yv.mean("t")
    num = (u.conj() * v).sum("t")
    if p.get("api", "corr") == "cov":
        n_valid = valid.sum("t")
        return complex((num / (n_valid - p.get("ddof", 1))).item())
    denom = np.sqrt((abs(u) ** 2).sum("t") * (abs(v) ** 2).sum("t"))
    return complex((num / denom).item())
