"""Condition, sampler, and workaround for KWR-2026-0229."""
import math


def sample(rng):
    scoring = rng.choice(["neg_mean_squared_error", "neg_mean_absolute_error"])
    cv = rng.choice([2, 3, 4, 5, 6])
    n_perm = rng.choice([4, 7, 9])
    seed = rng.randint(0, 500)
    mode = rng.randint(0, 9)

    if mode in (0, 1):
        fold_size = rng.choice([2, 4])
        n = cv * fold_size
        y = [rng.randint(-8, 12) * 0.25 for _ in range(n)]
    elif mode in (2, 3):
        fold_size = rng.choice([2, 4])
        n = cv * fold_size
        pool = [0.1, 0.2, 0.3, 0.6, 0.7, 0.9, 1.1, 1.3, -0.3, -0.7]
        y = [rng.choice(pool) for _ in range(n)]
    elif mode in (4, 5, 6):
        fold_size = rng.choice([3, 5, 6])
        n = cv * fold_size
        pool = [0.1, 0.2, 0.3, 0.5, 0.7, 1.0, 1.3, 2.0, 3.0, -0.4, 1.7]
        y = [rng.choice(pool) for _ in range(n)]
    elif mode == 7:
        fold_size = rng.choice([2, 3, 5])
        n = cv * fold_size
        val = rng.choice([0.0, 0.3, 0.7, 1.0, -0.3])
        y = [val] * n
    else:
        fold_size = 3
        n = cv * fold_size
        y = [float(3 * rng.randint(0, 8)) for _ in range(n)]

    return {
        "y": y,
        "scoring": scoring,
        "cv": cv,
        "n_permutations": n_perm,
        "seed": seed,
    }


def applies(p):
    y = p["y"]
    cv = p.get("cv", 5)
    if cv <= 1 or len(y) % cv != 0:
        return False
    fold_size = len(y) // cv
    scoring = p.get("scoring", "neg_mean_squared_error")
    losses = [float(v) * float(v) if scoring == "neg_mean_squared_error" else abs(float(v)) for v in y]
    if len(set(losses)) <= 1:
        return False

    n = len(losses)
    asc = sorted(losses)
    desc = list(reversed(asc))
    orders = [losses, asc, desc]
    for step in (2, 3, 5, 7):
        if math.gcd(step, n) == 1:
            orders.append([asc[(i * step) % n] for i in range(n)])
        else:
            orders.append([x for r in range(step) for x in asc[r::step]])
    mixed = []
    lo, hi = 0, n - 1
    while lo <= hi:
        mixed.append(asc[lo])
        if lo < hi:
            mixed.append(asc[hi])
        lo += 1
        hi -= 1
    for shift in range(min(n, 8)):
        orders.append(asc[shift:] + asc[:shift])
        orders.append(mixed[shift:] + mixed[:shift])

    def cv_mean(arr):
        f_acc = 0.0
        for f in range(cv):
            s_acc = 0.0
            base = f * fold_size
            for j in range(fold_size):
                s_acc += arr[base + j]
            f_acc += -(s_acc / fold_size)
        return f_acc / cv

    return len({cv_mean(o) for o in orders}) > 1


def workaround(p):
    import numpy as np
    from sklearn.dummy import DummyRegressor
    from sklearn.model_selection import permutation_test_score

    y = p["y"]
    X = np.arange(len(y)).reshape(-1, 1)
    score, perm_scores, _ = permutation_test_score(
        DummyRegressor(strategy="constant", constant=0.0),
        X,
        y,
        scoring=p.get("scoring", "neg_mean_squared_error"),
        cv=p.get("cv", 5),
        n_permutations=p["n_permutations"],
        random_state=p["seed"],
    )
    tol = 10.0 * np.finfo(np.asarray(score).dtype).eps * abs(float(score))
    return float((np.sum(perm_scores >= score - tol) + 1.0) / (len(perm_scores) + 1.0))
