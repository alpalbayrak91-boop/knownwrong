"""StratifiedGroupKFold(shuffle=True) scrambles group-to-fold mapping and loses stratification."""
import math


def cases():
    y = [0, 0, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 0, 0, 1, 1]
    g = [1, 1, 2, 2, 3, 3, 3, 4, 5, 5, 5, 5, 6, 6, 7, 7, 8, 8]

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


def _np_shuffle_indices(n, seed):
    mt = [0] * 624
    mt[0] = seed & 0xFFFFFFFF
    for i in range(1, 624):
        mt[i] = (1812433253 * (mt[i - 1] ^ (mt[i - 1] >> 30)) + i) & 0xFFFFFFFF
    state = [624]

    def next32():
        if state[0] >= 624:
            for kk in range(624):
                yy = (mt[kk] & 0x80000000) + (mt[(kk + 1) % 624] & 0x7FFFFFFF)
                mt[kk] = mt[(kk + 397) % 624] ^ (yy >> 1)
                if yy & 1:
                    mt[kk] ^= 0x9908B0DF
            state[0] = 0
        yy = mt[state[0]]
        state[0] += 1
        yy ^= (yy >> 11)
        yy ^= (yy << 7) & 0x9D2C5680
        yy ^= (yy << 15) & 0xEFC60000
        yy ^= (yy >> 18)
        return yy & 0xFFFFFFFF

    def rk_interval(mx):
        if mx == 0:
            return 0
        mask = mx
        mask |= mask >> 1
        mask |= mask >> 2
        mask |= mask >> 4
        mask |= mask >> 8
        mask |= mask >> 16
        while True:
            v = next32() & mask
            if v <= mx:
                return v

    arr = list(range(n))
    for i in range(n - 1, 0, -1):
        j = rk_interval(i)
        arr[i], arr[j] = arr[j], arr[i]
    return arr


def expected(p):
    y, g, k = p["y"], p["groups"], p["n_splits"]
    classes = sorted(set(y))
    c_idx = {c: i for i, c in enumerate(classes)}
    n_classes = len(classes)
    uniq_g = sorted(set(g))
    g_map = {gv: i for i, gv in enumerate(uniq_g)}
    n_g = len(uniq_g)
    g_inv = [g_map[gv] for gv in g]
    y_counts = [[0] * n_classes for _ in range(n_g)]
    for yi, gi in zip(y, g_inv):
        y_counts[gi][c_idx[yi]] += 1

    if p["shuffle"]:
        perm = _np_shuffle_indices(n_g, 0 if p["seed"] is None else int(p["seed"]))
        y_counts = [y_counts[i] for i in perm]
        inv_perm = [0] * n_g
        for new_i, old_i in enumerate(perm):
            inv_perm[old_i] = new_i
        g_inv = [inv_perm[gi] for gi in g_inv]

    total_y = [sum(row[c] for row in y_counts) for c in range(n_classes)]

    def seq_mean(xs):
        acc = 0.0
        for x in xs:
            acc += x
        return acc / len(xs)

    def row_std(row):
        m = seq_mean([float(v) for v in row])
        return math.sqrt(seq_mean([(float(v) - m) ** 2 for v in row]))

    order = sorted(range(n_g), key=lambda i: -row_std(y_counts[i]))
    y_fold = [[0] * n_classes for _ in range(k)]
    g_per_fold = [set() for _ in range(k)]

    def eval_add(gy, f):
        stds = []
        for c in range(n_classes):
            if total_y[c] == 0:
                stds.append(0.0)
                continue
            vals = [(float(y_fold[fi][c] + (gy[c] if fi == f else 0)) / float(total_y[c])) for fi in range(k)]
            m = seq_mean(vals)
            stds.append(math.sqrt(seq_mean([(v - m) ** 2 for v in vals])))
        return seq_mean(stds)

    for gi in order:
        gy = y_counts[gi]
        best_f, best_eval, best_cnt = None, None, None
        for f in range(k):
            ev = eval_add(gy, f)
            cnt = sum(y_fold[f])
            if best_f is None or ev < best_eval or (abs(ev - best_eval) <= 1e-8 + 1e-5 * abs(best_eval) and cnt < best_cnt):
                best_f, best_eval, best_cnt = f, ev, cnt
        for c in range(n_classes):
            y_fold[best_f][c] += gy[c]
        g_per_fold[best_f].add(gi)

    rates = []
    for f in range(k):
        test_y = [yi for yi, gi in zip(y, g_inv) if gi in g_per_fold[f]]
        rates.append(sum(test_y) / len(test_y))
    return float(max(rates) - min(rates))
