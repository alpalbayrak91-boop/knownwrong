import random


def sample(rng):
    k = rng.choice([2, 3])
    shuffle = rng.choice([True, True, False])
    seed = rng.randrange(100) if shuffle else None
    homogeneous = rng.random() < 0.35

    y, g = [], []
    if homogeneous:
        # Every group has the exact same class-count vector -> shuffling is a no-op
        n_groups = k * rng.choice([2, 3])
        zeros = rng.choice([1, 2])
        ones = rng.choice([1, 2])
        for gid in range(n_groups):
            y.extend([0] * zeros + [1] * ones)
            g.extend([gid] * (zeros + ones))
    else:
        # Build k identical copies of a heterogeneous group block so a 0-spread
        # partition always exists and greedy std-descending assignment finds it.
        # Each copy has pure-0 and pure-1 groups of matching size (e.g., 2 zeros + 2 ones,
        # plus optional 1 zero + 1 one), so group class-count rows differ.
        big = rng.choice([2, 3])
        small = rng.choice([1, 2])
        gid = 0
        # Pure-positive and pure-negative groups of size `big` (k of each)
        for _ in range(k):
            y.extend([1] * big)
            g.extend([gid] * big)
            gid += 1
        for _ in range(k):
            y.extend([0] * big)
            g.extend([gid] * big)
            gid += 1
        # Add k extra mixed or smaller groups if k == 2 (to keep <= 8 groups for brute-force expected)
        if k == 2 and rng.random() < 0.5:
            for _ in range(k):
                y.extend([0] * small + [1] * small)
                g.extend([gid] * (2 * small))
                gid += 1
    return {"y": y, "groups": g, "n_splits": k, "shuffle": shuffle, "seed": seed}


def applies(p):
    if not p["shuffle"]:
        return False
    y, g = p["y"], p["groups"]
    counts = {}
    for yi, gi in zip(y, g):
        c0, c1 = counts.get(gi, (0, 0))
        counts[gi] = (c0 + (1 - yi), c1 + yi)
    return len(set(counts.values())) > 1


def workaround(p):
    import numpy as np
    from sklearn.model_selection import StratifiedGroupKFold

    X = np.ones((len(p["y"]), 2))
    y = np.asarray(p["y"])
    groups = np.asarray(p["groups"])
    splitter = StratifiedGroupKFold(n_splits=p["n_splits"], shuffle=False)
    rates = [
        float(y[test_indices].mean())
        for _, test_indices in splitter.split(X, y, groups)
    ]
    return float(max(rates) - min(rates))
