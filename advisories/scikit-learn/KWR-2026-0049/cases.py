"""StratifiedGroupKFold(shuffle=True) can lose stratification entirely.

The affected implementation shuffles the per-group class-count matrix without
remapping the sample-to-group indices.  We observe the peak-to-peak spread of
the fold positive-class rates and independently compute the best spread possible
without splitting a group.
"""
import itertools


def cases():
    # Eight groups, 18 samples and six positives.  A perfect three-fold partition
    # exists: {5,8}, {3,4,6}, {1,2,7}, each with two positives among six samples.
    y = [0, 0, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 0, 0, 1, 1]
    g = [1, 1, 2, 2, 3, 3, 3, 4, 5, 5, 5, 5, 6, 6, 7, 7, 8, 8]

    # In these near misses every group has exactly the same size and class-count
    # row.  Shuffling that matrix is therefore a no-op, even with shuffle=True.
    thirds_y = [0, 0, 1] * 6
    thirds_g = [group for group in range(6) for _ in range(3)]
    halves_y = [0, 1] * 8
    halves_g = [group for group in range(8) for _ in range(2)]

    def payload(y_values, group_values, n_splits, shuffle, seed):
        return {
            "y": y_values,
            "groups": group_values,
            "n_splits": n_splits,
            "shuffle": shuffle,
            "seed": seed,
        }

    return [
        ("shuffle=True, seed 42", True, payload(y, g, 3, True, 42)),
        ("shuffle=True, seed 0", True, payload(y, g, 3, True, 0)),
        ("shuffle=True, seed 7", True, payload(y, g, 3, True, 7)),
        ("shuffle=False disables the faulty permutation", False,
         payload(y, g, 3, False, None)),
        ("identical three-sample group rows", False,
         payload(thirds_y, thirds_g, 3, True, 42)),
        ("identical two-sample group rows, four folds", False,
         payload(halves_y, halves_g, 4, True, 0)),
    ]


def observed(p):
    import numpy as np
    from sklearn.model_selection import StratifiedGroupKFold

    X = np.ones((len(p["y"]), 2))
    y = np.asarray(p["y"])
    groups = np.asarray(p["groups"])
    splitter = StratifiedGroupKFold(
        n_splits=p["n_splits"],
        shuffle=p["shuffle"],
        random_state=p["seed"],
    )
    rates = [
        float(y[test_indices].mean())
        for _, test_indices in splitter.split(X, y, groups)
    ]
    return float(max(rates) - min(rates))


def expected(p):
    # The documented rule is to "return stratified folds with non-overlapping
    # groups", preserving class percentages.  For these small binary problems,
    # enumerate every group-respecting partition and compute the minimum possible
    # peak-to-peak spread of fold positive rates.  Zero means perfectly stratified;
    # in particular, the trigger data have the explicit zero-spread partition
    # described above, so their old positive spreads are not forced by the groups.
    y, g, k = p["y"], p["groups"], p["n_splits"]
    group_ids = sorted(set(g))
    stats = []
    for group in group_ids:
        members = [value for value, grp in zip(y, g) if grp == group]
        stats.append((len(members), sum(members)))  # size, positive count

    best = float("inf")
    for assignment in itertools.product(range(k), repeat=len(stats)):
        if len(set(assignment)) != k:  # exclude empty folds
            continue
        rates = []
        for fold in range(k):
            size = sum(
                stat[0] for stat, label in zip(stats, assignment)
                if label == fold
            )
            positives = sum(
                stat[1] for stat, label in zip(stats, assignment)
                if label == fold
            )
            rates.append(positives / size)
        best = min(best, max(rates) - min(rates))
    return float(best)
