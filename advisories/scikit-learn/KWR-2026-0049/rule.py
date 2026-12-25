"""Condition, sampler, and workaround for KWR-2026-0049."""


def sample(rng):
    n_splits = rng.choice([2, 3, 4])
    n_groups = rng.randint(n_splits + 1, 9)
    mode = rng.randint(0, 9)

    if mode in (0, 1):
        shuffle = False
        seed = None
    else:
        shuffle = True
        seed = rng.randint(0, 999)

    g_labels = rng.sample(range(1, 40), n_groups)
    y, groups = [], []

    if mode in (2, 3):
        neg = rng.randint(1, 3)
        pos = rng.randint(1, 3)
        for gid in g_labels:
            block = [0] * neg + [1] * pos
            rng.shuffle(block)
            y.extend(block)
            groups.extend([gid] * (neg + pos))
    elif mode == 4:
        mults = [rng.randint(1, 3) for _ in range(n_groups)]
        if len(set(mults)) == 1:
            mults[0] = (mults[0] % 3) + 1
        base_neg = rng.randint(1, 2)
        base_pos = rng.randint(1, 2)
        for gid, m in zip(g_labels, mults):
            block = [0] * (base_neg * m) + [1] * (base_pos * m)
            rng.shuffle(block)
            y.extend(block)
            groups.extend([gid] * len(block))
    else:
        for gid in g_labels:
            sz = rng.randint(1, 5)
            pos = rng.randint(0, sz)
            block = [0] * (sz - pos) + [1] * pos
            rng.shuffle(block)
            y.extend(block)
            groups.extend([gid] * sz)
        while sum(y) < n_splits:
            idx0 = y.index(0)
            y[idx0] = 1
        while len(y) - sum(y) < n_splits:
            idx1 = y.index(1)
            y[idx1] = 0

    if rng.random() < 0.5:
        idx = list(range(len(y)))
        rng.shuffle(idx)
        y = [y[i] for i in idx]
        groups = [groups[i] for i in idx]

    return {
        "y": y,
        "groups": groups,
        "n_splits": n_splits,
        "shuffle": shuffle,
        "seed": seed,
    }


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
    if p["shuffle"]:
        _, groups_inv = np.unique(groups, return_inverse=True)
        rng = np.random.RandomState(p["seed"])
        perm = np.arange(int(groups_inv.max()) + 1)
        rng.shuffle(perm)
        inv_perm = np.empty_like(perm)
        inv_perm[perm] = np.arange(perm.size)
        groups = inv_perm[groups_inv]
    splitter = StratifiedGroupKFold(n_splits=p["n_splits"], shuffle=False)
    rates = [
        float(y[test_indices].mean())
        for _, test_indices in splitter.split(X, y, groups)
    ]
    return float(max(rates) - min(rates))
