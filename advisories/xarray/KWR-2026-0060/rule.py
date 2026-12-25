"""Executable condition and workaround for KWR-2026-0060."""
import math


def sample(rng):
    api = rng.choice(["corr", "cov"])
    ddof = rng.choice([0, 1]) if api == "cov" else 1
    n = rng.randint(4, 8)
    scale = rng.choice([1e-3, 1.0, 100.0])

    kind = rng.choice([
        "self_complex", "two_complex", "pure_imag",
        "real", "const_imag", "one_real",
    ])
    if kind == "real":
        dtype = rng.choice(["float64", "complex128"])
        x = [rng.uniform(-5, 5) * scale for _ in range(n)]
        y = [rng.uniform(-5, 5) * scale for _ in range(n)]
        if dtype == "complex128":
            x = [complex(v, 0.0) for v in x]
            y = [complex(v, 0.0) for v in y]
    elif kind == "const_imag":
        dtype = rng.choice(["complex128", "complex64"])
        c1 = rng.uniform(-4, 4) * scale
        c2 = rng.uniform(-4, 4) * scale
        x = [complex(rng.uniform(-5, 5) * scale, c1) for _ in range(n)]
        y = [complex(rng.uniform(-5, 5) * scale, c2) for _ in range(n)]
    elif kind == "one_real":
        dtype = rng.choice(["complex128", "complex64"])
        a = [complex(rng.uniform(-5, 5) * scale, 0.0) for _ in range(n)]
        b = [complex(rng.uniform(-5, 5) * scale, rng.uniform(-5, 5) * scale) for _ in range(n)]
        x, y = (a, b) if rng.random() < 0.5 else (b, a)
    elif kind == "pure_imag":
        dtype = rng.choice(["complex128", "complex64"])
        x = [complex(0.0, rng.uniform(-5, 5) * scale) for _ in range(n)]
        y = [complex(0.0, rng.uniform(-5, 5) * scale) for _ in range(n)]
    elif kind == "self_complex":
        dtype = rng.choice(["complex128", "complex64"])
        x = [complex(rng.uniform(-5, 5) * scale, rng.uniform(-5, 5) * scale) for _ in range(n)]
        y = None
    else:
        dtype = rng.choice(["complex128", "complex64"])
        x = [complex(rng.uniform(-5, 5) * scale, rng.uniform(-5, 5) * scale) for _ in range(n)]
        y = [complex(rng.uniform(-5, 5) * scale, rng.uniform(-5, 5) * scale) for _ in range(n)]

    if n >= 5 and rng.random() < 0.25:
        idx = rng.randrange(n)
        x[idx] = None
        if y is not None and rng.random() < 0.5:
            y[(idx + 1) % n] = None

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

    m_wrong = math.hypot(r_part - i_part, cross_a + cross_b) / denom
    m_right = math.hypot(r_part + i_part, cross_a - cross_b) / denom
    scale = max(m_wrong, m_right, 1.0e-12)
    tol = 1e-4 * scale

    if 2.0 * abs(i_part) / denom > tol:
        return True
    return abs(m_wrong - m_right) > tol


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
