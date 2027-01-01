from collections import Counter, defaultdict


def applies(p):
    if not p.get('shuffle', False):
        return False
    group_counts = defaultdict(Counter)
    for y_val, g_val in zip(p['y'], p['groups']):
        group_counts[g_val][y_val] += 1
    counts = list(group_counts.values())
    if len(counts) <= 1:
        return False
    first = counts[0]
    return any(c != first for c in counts[1:])


def workaround(p):
    import numpy as np
    from sklearn.model_selection import StratifiedGroupKFold
    X = np.ones((len(p['y']), 2))
    y, groups = np.asarray(p['y']), np.asarray(p['groups'])
    rng = np.random.RandomState(p['seed'])
    _, groups_inv = np.unique(groups, return_inverse=True)
    perm = np.arange(groups_inv.max() + 1)
    rng.shuffle(perm)
    inv_perm = np.empty_like(perm)
    inv_perm[perm] = np.arange(perm.size)
    remapped = inv_perm[groups_inv]
    splitter = StratifiedGroupKFold(n_splits=p['n_splits'], shuffle=False)
    rates = [float(y[test_indices].mean()) for _, test_indices in splitter.split(X, y, remapped)]
    return float(max(rates) - min(rates))
