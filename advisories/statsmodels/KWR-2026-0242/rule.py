import random


def sample(rng: random.Random):
    stat = rng.choice(["diff", "risk-ratio", "odds-ratio", "arcsin"])
    zc = rng.choice([None, 0.0, "clip", 0.5, 0.5, 0.25, 1.0, "tac", "tac"])
    k = rng.randint(1, 4)
    a_list, na_list, c_list, nc_list = [], [], [], []
    all_zero_batch = zc not in (None, 0.0) and rng.random() < 0.25
    zero_prob = 0.35 if zc not in (None, 0.0) else 0.0
    for _ in range(k):
        na = rng.randint(8, 50)
        nc = na if rng.random() < 0.2 else rng.randint(8, 50)
        if all_zero_batch:
            kind = rng.choice(["a0", "c0", "b0", "d0"])
            if kind == "a0":
                a, c = 0, rng.randint(1, nc - 1)
            elif kind == "c0":
                a, c = rng.randint(1, na - 1), 0
            elif kind == "b0":
                a, c = na, rng.randint(1, nc - 1)
            else:
                a, c = rng.randint(1, na - 1), nc
        else:
            if rng.random() < zero_prob:
                a = rng.choice([0, na])
            else:
                a = rng.randint(1, na - 2)
            if rng.random() < zero_prob:
                c = rng.choice([0, nc])
            else:
                c = rng.randint(1, nc - 2)
        a_list.append(float(a))
        na_list.append(float(na))
        c_list.append(float(c))
        nc_list.append(float(nc))
    return {"a": a_list, "na": na_list, "c": c_list, "nc": nc_list, "statistic": stat, "zero_correction": zc}


def applies(p):
    zc = p["zero_correction"]
    if zc in (None, "clip", 0, 0.0):
        return False
    return any(min(a, na - a, c, nc - c) > 0 for a, na, c, nc in zip(p["a"], p["na"], p["c"], p["nc"]))


def workaround(p):
    import numpy as np
    from statsmodels.stats.meta_analysis import effectsize_2proportions

    a = np.array(p["a"], dtype=float)
    na = np.array(p["na"], dtype=float)
    c = np.array(p["c"], dtype=float)
    nc = np.array(p["nc"], dtype=float)
    zmask = (a == 0) | (a == na) | (c == 0) | (c == nc)
    eff = np.empty(len(a), dtype=float)
    var = np.empty(len(a), dtype=float)
    if np.any(zmask):
        e_z, v_z = effectsize_2proportions(
            a[zmask], na[zmask], c[zmask], nc[zmask],
            statistic=p["statistic"], zero_correction=p["zero_correction"],
        )
        eff[zmask], var[zmask] = e_z, v_z
    if np.any(~zmask):
        e_nz, v_nz = effectsize_2proportions(
            a[~zmask], na[~zmask], c[~zmask], nc[~zmask],
            statistic=p["statistic"], zero_correction=None,
        )
        eff[~zmask], var[~zmask] = e_nz, v_nz
    return [[float(e), float(v)] for e, v in zip(eff, var)]
