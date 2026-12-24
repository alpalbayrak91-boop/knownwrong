"""Rule for KWR-2026-0253: weighted closest_observation tie-breaking parity."""
from fractions import Fraction


def sample(rng):
    # Choose total weight from powers of 2 so (k + 0.5)/total is exact in binary float64.
    total = rng.choice([4, 8, 16])
    n = rng.randint(2, min(6, total))
    # Partition total into n positive integer weights.
    cuts = sorted(rng.sample(range(1, total), n - 1))
    w = [cuts[0]] + [cuts[i] - cuts[i - 1] for i in range(1, len(cuts))] + [total - cuts[-1]]

    # Generate values (mostly distinct, sometimes with duplicates).
    base = sorted(rng.sample(range(-20, 21), n))
    if rng.random() < 0.15 and n >= 3:
        idx = rng.randint(0, n - 2)
        base[idx + 1] = base[idx]
    x = [float(v) if rng.random() < 0.5 else v for v in base]

    # Pick p before shuffling/zero-weight insertion: 65% at a cumulative boundary tie,
    # 15% at an arbitrary half-rank, 20% at non-tie ranks.
    r_choice = rng.random()
    if r_choice < 0.65:
        k = rng.choice(cuts)
        p = (k + 0.5) / total
    elif r_choice < 0.80:
        k = rng.randint(1, total - 1)
        p = (k + 0.5) / total
    else:
        p = rng.choice([0.0, 0.25, 0.5, 0.75, 1.0, rng.randint(1, total - 1) / total])

    # Occasionally inject a zero-weight element.
    if rng.random() < 0.25:
        pos = rng.randint(0, len(x))
        x.insert(pos, rng.randint(-25, 25))
        w.insert(pos, 0)

    # Occasionally shuffle (x, w) together.
    if rng.random() < 0.4:
        pairs = list(zip(x, w))
        rng.shuffle(pairs)
        x = [a for a, _ in pairs]
        w = [b for _, b in pairs]

    return {"x": x, "w": w, "p": p}


def applies(p):
    pairs = sorted((v, wt) for v, wt in zip(p["x"], p["w"]) if wt > 0)
    total = sum(wt for _, wt in pairs)
    if total == 0:
        return False
    r = Fraction(p["p"]) * total
    # Exact tie at k + 1/2
    if r.denominator != 2:
        return False
    k = r.numerator // 2
    if k < 1 or k >= total:
        return False
    cum = 0
    for i, (val, wt) in enumerate(pairs):
        cum += wt
        if cum == k:
            # Tie straddles element i and i + 1; bug triggers iff values differ
            # and k has the same parity as zero-based positive-weight index i.
            return pairs[i][0] != pairs[i + 1][0] and (k % 2 == i % 2)
        if cum > k:
            return False
    return False


def workaround(p):
    import numpy as np
    from scipy.stats import quantile

    expanded = np.repeat(p["x"], p["w"])
    return float(quantile(expanded, p["p"], method="closest_observation"))
