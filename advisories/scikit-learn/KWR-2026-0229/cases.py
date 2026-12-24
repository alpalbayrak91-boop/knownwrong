"""Rounding can make permutation_test_score discard mathematically certain ties."""


def cases():
    original_y = [0.5, 1.0, 0.7, 0.6, 1.3, 0.7, 0.3, 0.2, 1.0, 0.3]
    return [
        ("issue example, MSE rounding loses ties", True,
         {"y": original_y, "scoring": "neg_mean_squared_error", "cv": 5, "n_permutations": 199, "seed": 0}),
        ("MAE with non-exact decimals loses ties", True,
         {"y": original_y, "scoring": "neg_mean_absolute_error", "cv": 5, "n_permutations": 199, "seed": 1}),
        ("MAE with integers and fold size 3 loses ties", True,
         {"y": [0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0], "scoring": "neg_mean_absolute_error", "cv": 3, "n_permutations": 199, "seed": 0}),
        ("exact integer arithmetic, power-of-2 fold size", False,
         {"y": [0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0], "scoring": "neg_mean_squared_error", "cv": 5, "n_permutations": 99, "seed": 0}),
        ("exact integers with MAE, power-of-2 fold size", False,
         {"y": [1.0, 1.0, 2.0, 2.0, 3.0, 3.0, 4.0, 4.0, 5.0, 5.0], "scoring": "neg_mean_absolute_error", "cv": 5, "n_permutations": 99, "seed": 1}),
        ("exact binary fractions, power-of-2 fold size", False,
         {"y": [0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 4.5], "scoring": "neg_mean_squared_error", "cv": 5, "n_permutations": 99, "seed": 2}),
    ]


def observed(p):
    import numpy as np
    from sklearn.dummy import DummyRegressor
    from sklearn.model_selection import permutation_test_score

    y = p["y"]
    X = np.arange(len(y)).reshape(-1, 1)
    _, _, pvalue = permutation_test_score(
        DummyRegressor(strategy="constant", constant=0.0),
        X,
        y,
        scoring=p.get("scoring", "neg_mean_squared_error"),
        cv=p.get("cv", 5),
        n_permutations=p["n_permutations"],
        random_state=p["seed"],
    )
    return float(pvalue)


def expected(p):
    # Constant predictor 0.0 with equal-sized CV folds has identical additive
    # MSE or MAE for every permutation of y, so all permutations are ties.
    n = p["n_permutations"]
    return (1.0 + n) / (1.0 + n)
