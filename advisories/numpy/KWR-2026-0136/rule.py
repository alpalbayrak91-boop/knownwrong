import random

BOUNDARY = 8192


def sample(rng: random.Random):
    layout = rng.choice(["2d1", "2d1_F", "3d11", "3d21", "noncontig", "1d", "1dN", "2d2"])
    dtype = rng.choice(["intp", "int64", "int32"])
    order = rng.choice(["C", "F"])
    shape = rng.choice([[50000], [1000, 1000], [10, 100, 100]])
    r = rng.random()
    if r < 0.60:
        n = rng.choice([BOUNDARY + 2, BOUNDARY + 4, BOUNDARY + 10, 2 * BOUNDARY + 4])
        pos = rng.randint(BOUNDARY + 1, n - 1)
    elif r < 0.72:
        n = 2 * BOUNDARY + 4
        pos = 2 * BOUNDARY
    else:
        n = rng.choice([100, BOUNDARY, BOUNDARY + 1])
        pos = n - 1
    if layout in ("3d21", "2d2") and n % 2 == 1:
        n += 1
        pos = min(pos, n - 1)
    return {"shape": shape, "n": n, "pos": pos, "layout": layout, "order": order, "dtype": dtype}


def applies(p):
    if p["dtype"] not in ("intp", "int64", "int_"):
        return False
    if p["layout"] not in ("2d1", "2d1_F", "3d11", "3d21", "noncontig"):
        return False
    return p["n"] > BOUNDARY + 1 and (p["pos"] >= BOUNDARY) and (p["pos"] % BOUNDARY != 0)


def workaround(p):
    import numpy as np

    dt = getattr(np, p["dtype"])
    n, pos = p["n"], p["pos"]
    layout = p["layout"]
    if layout == "2d1":
        indices = np.arange(n, dtype=dt)[:, None].copy()
    elif layout == "2d1_F":
        indices = np.arange(n, dtype=dt)[:, None].copy(order="F")
    elif layout == "3d11":
        indices = np.arange(n, dtype=dt)[:, None, None].copy()
    elif layout == "3d21":
        indices = np.arange(n, dtype=dt).reshape(-1, 2, 1).copy()
    elif layout == "noncontig":
        indices = np.arange(n * 2, dtype=dt)[::2, None]
    elif layout == "1dN":
        indices = np.arange(n, dtype=dt)[None, :].copy()
    elif layout == "2d2":
        indices = np.arange(n, dtype=dt).reshape(-1, 2).copy()
    else:
        indices = np.arange(n, dtype=dt)

    flat_coords = np.unravel_index(indices.ravel(), tuple(p["shape"]), order=p["order"])
    coords = tuple(c.reshape(indices.shape) for c in flat_coords)
    return [int(c.ravel()[pos]) for c in coords]
