"""Rule for KWR-2026-0253: weighted closest_observation tie-breaking parity."""


def sample(rng):
    # Vary total weight across both powers of 2 and non-powers of 2 (5, 6, 10, 12).
    total = rng.choice([3, 4, 5, 6, 8, 10, 12, 16])
    n = rng.randint(2, min(6, total))
    cuts = sorted(rng.sample(range(1, total), n - 1))
    w_ints = [cuts[0]] + [cuts[i] - cuts[i - 1] for i in range(1, len(cuts))] + [total - cuts[-1]]

    base = sorted(rng.sample(range(-25, 26), n))
    if rng.random() < 0.2 and n >= 3:
        idx = rng.randint(0, n - 2)
        base[idx + 1] = base[idx]
    x = [float(v) if rng.random() < 0.5 else v for v in base]

    use_float_weights = rng.random() < 0.3
    w = [float(v) if use_float_weights else v for v in w_ints]

    r_choice = rng.random()
    if r_choice < 0.60:
        k = rng.choice(cuts)
        p = (k + 0.5) / total
    elif r_choice < 0.78:
        k = rng.randint(1, total - 1)
        p = (k + 0.5) / total
    else:
        p = rng.choice([0.0, 0.2, 0.25, 0.3, 0.5, 0.7, 0.75, 1.0, round(rng.uniform(0.01, 0.99), 3)])

    if rng.random() < 0.3:
        pos = rng.randint(0, len(x))
        x.insert(pos, rng.randint(-25, 25))
        w.insert(pos, 0.0 if use_float_weights else 0)

    if rng.random() < 0.45:
        pairs = list(zip(x, w))
        rng.shuffle(pairs)
        x = [a for a, _ in pairs]
        w = [b for _, b in pairs]

    return {"x": x, "w": w, "p": p}


def applies(p):
    pairs = sorted((float(v), int(wt)) for v, wt in zip(p["x"], p["w"]) if wt > 0)
    total = sum(wt for _, wt in pairs)
    if total == 0:
        return False
    jg = float(p["p"]) * float(total) - 0.5
    if jg % 1.0 != 0.0:
        return False
    k = int(jg)
    if k < 1 or k >= total:
        return False
    cum = 0
    for i, (_, wt) in enumerate(pairs):
        cum += wt
        if cum == k:
            return pairs[i][0] != pairs[i + 1][0] and (k % 2 == i % 2)
        if cum > k:
            return False
    return False


def workaround(p):
    import numpy as np
    from scipy.stats import quantile

    w_int = np.asarray(p["w"], dtype=np.int64)
    expanded = np.repeat(p["x"], w_int)
    return float(quantile(expanded, p["p"], method="closest_observation"))
