"""Condition, sampler, and workaround for KWR-2026-0229."""


def _is_power_of_two(k):
    return k > 0 and (k & (k - 1)) == 0


def _is_exact_binary_half(v):
    return (v * 2.0) == int(v * 2.0)


def sample(rng):
    scoring = rng.choice(["neg_mean_squared_error", "neg_mean_absolute_error"])
    want_trigger = rng.random() < 0.5
    if want_trigger:
        if rng.random() < 0.7:
            cv = rng.choice([3, 4, 5])
            fold_size = rng.choice([2, 3])
            n = cv * fold_size
            y = [round(rng.randint(1, 15) * 0.1, 1) for _ in range(n)]
            if all(_is_exact_binary_half(v) for v in y):
                y[0] = 0.3
        else:
            cv = rng.choice([3, 4])
            fold_size = 3
            n = cv * fold_size
            y = [float(rng.randint(0, 9)) for _ in range(n)]
    else:
        cv = rng.choice([3, 4, 5])
        fold_size = rng.choice([2, 4])
        n = cv * fold_size
        if rng.random() < 0.5:
            y = [float(rng.randint(0, 9)) for _ in range(n)]
        else:
            y = [rng.randint(0, 10) * 0.5 for _ in range(n)]

    return {
        "y": y,
        "scoring": scoring,
        "cv": cv,
        "n_permutations": rng.choice([29, 49, 79]),
        "seed": rng.randint(0, 50),
    }


def applies(p):
    y = p["y"]
    cv = p.get("cv", 5)
    fold_size = len(y) // cv
    if not _is_power_of_two(fold_size):
        return True
    return any(not _is_exact_binary_half(v) for v in y)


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
