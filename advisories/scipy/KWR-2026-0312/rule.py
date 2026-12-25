import math
import random


def _to_grid(val):
    if not isinstance(val, list):
        return [[val]], (1, 1)
    if not val:
        return [[]], (1, 0)
    if isinstance(val[0], list):
        return val, (len(val), len(val[0]))
    return [val], (1, len(val))


def _broadcast_triples(p):
    gx, sx = _to_grid(p["x"])
    gn, sn = _to_grid(p["n"])
    gp, sp = _to_grid(p["p"])
    rows = max(sx[0], sn[0], sp[0])
    cols = max(sx[1], sn[1], sp[1])
    loc = p.get("loc", 0)
    out = []
    for r in range(rows):
        for c in range(cols):
            xv = gx[r if sx[0] > 1 else 0][c if sx[1] > 1 else 0]
            nv = gn[r if sn[0] > 1 else 0][c if sn[1] > 1 else 0]
            pv = gp[r if sp[0] > 1 else 0][c if sp[1] > 1 else 0]
            out.append((xv - loc, nv, pv))
    return out


def _cdf(x_s, n, prob):
    if x_s < 0:
        return 0.0
    if prob >= 1.0:
        return 1.0
    k_max = math.floor(x_s)
    mass = prob ** n
    cdf = mass
    for k in range(1, k_max + 1):
        mass *= (n + k - 1) * (1.0 - prob) / k
        cdf += mass
    return min(1.0, cdf)


def sample(rng: random.Random):
    mode = rng.choice([
        "scalar_call", "1d_array", "1d_array", "2d_grid",
        "float_loc_int_diff", "p_one_boundary", "scalar_x_array_p",
    ])
    loc = rng.choice([0, 0, -2, 3])
    if mode == "scalar_call":
        n = rng.choice([2.0, 4.8, 6.5])
        p = rng.choice([0.3, 0.45, 0.75])
        x = loc + rng.randint(-1, 14) + rng.choice([0, 0, 0.25, 0.5])
        return {"x": x, "n": n, "p": p, "loc": loc}
    if mode == "scalar_x_array_p":
        x = loc + rng.randint(0, 6)
        n = rng.choice([3.0, 4.8])
        p = [rng.choice([0.15, 0.45, 0.85, 1.0]) for _ in range(rng.randint(2, 5))]
        return {"x": x, "n": n, "p": p, "loc": loc}
    if mode == "float_loc_int_diff":
        frac = rng.choice([0.25, 0.5, 0.75])
        floc = rng.randint(-2, 4) + frac
        ks = sorted([rng.randint(0, 14) for _ in range(rng.randint(2, 4))])
        return {"x": [floc + k for k in ks], "n": 4.8, "p": 0.45, "loc": floc}
    if mode == "p_one_boundary":
        n = rng.choice([2.0, 3.5, 5.0])
        if rng.random() < 0.5:
            return {"x": [loc, loc], "n": n, "p": [1.0, 0.15], "loc": loc}
        return {"x": [loc + rng.choice([0, 0.5, 1, 1.5])], "n": n, "p": 1.0, "loc": loc}
    if mode == "2d_grid":
        x = [[loc + rng.randint(0, 12) for _ in range(2)] for _ in range(2)]
        n = [[rng.choice([2.5, 5.0])], [rng.choice([3.0, 6.0])]]
        p = [[rng.choice([0.2, 0.8]), rng.choice([0.25, 0.75])]]
        return {"x": x, "n": n, "p": p, "loc": loc}

    length = rng.choice([2, 3, 4, 5])
    use_float = rng.random() < 0.25
    if use_float:
        xs = [loc + rng.randint(0, 18) + rng.choice([0.0, 0.25, 0.5, 0.75]) for _ in range(length)]
    else:
        xs = [loc + rng.randint(0, 18) for _ in range(length)]
    if rng.random() < 0.35:
        xs.sort()
    elif rng.random() < 0.2:
        xs.sort(reverse=True)

    param_mode = rng.choice(["scalar", "scalar", "array_p", "array_n"])
    if param_mode == "scalar":
        n = rng.choice([2, 4, 4.8, 6.5])
        p = rng.choice([0.25, 0.45, 0.65, 0.8])
    elif param_mode == "array_p":
        n = rng.choice([3.0, 4.8])
        p = [rng.choice([0.15, 0.45, 0.85]) for _ in range(length)]
    else:
        n = [rng.choice([0.8, 3.5, 8.0]) for _ in range(length)]
        p = rng.choice([0.35, 0.55])
    return {"x": xs, "n": n, "p": p, "loc": loc}


def applies(p):
    seen_high = False
    for x_s, n, prob in _broadcast_triples(p):
        if x_s < 0:
            continue
        c = _cdf(x_s, n, prob)
        if c > 0.5:
            if x_s != math.floor(x_s):
                return True
            seen_high = True
        else:
            if seen_high:
                return True
    return False


def workaround(p):
    import numpy as np
    from scipy.stats import nbinom

    x, n, prob, loc = p["x"], p["n"], p["p"], p.get("loc", 0)
    cdf = np.asarray(nbinom.cdf(x, n, prob, loc=loc), dtype=float)
    sf = np.asarray(nbinom.sf(x, n, prob, loc=loc), dtype=float)
    with np.errstate(divide="ignore"):
        out = np.where(cdf > 0.5, np.log1p(-sf), np.log(cdf))
    return [float(v) for v in np.asarray(out, dtype=float).ravel()]
