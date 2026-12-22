"""Rounding can make permutation_test_score discard mathematically certain ties.

A constant predictor has the same mean squared error for every ordering of y when
all CV folds have equal sizes. The affected release compares scores with exact >=,
so a permuted score that rounds a few ulps below the observed score is not counted
as a tie. The fixed release uses a relative tolerance in this comparison.
"""


def cases():
    original_y = [0.5, 1.0, 0.7, 0.6, 1.3, 0.7, 0.3, 0.2, 1.0, 0.3]
    return [
        ("issue example, rounding loses ties", True,
         {"y": original_y, "n_permutations": 999, "seed": 0}),
        ("same values, other permutation count and seed", True,
         {"y": original_y, "n_permutations": 199, "seed": 1}),
        ("other non-exact decimal values", True,
         {"y": [0.1, 0.9, 0.4, 0.8, 0.2, 0.7, 0.3, 0.6, 0.5, 0.0],
          "n_permutations": 499, "seed": 2}),

        # Near misses: these values make every squaring, fold sum, and final sum
        # exact in binary floating point. Thus even the old exact comparison sees
        # every permuted score as equal to the observed score.
        ("exact integer arithmetic preserves ties", False,
         {"y": [0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0],
          "n_permutations": 199, "seed": 0}),
        ("exact repeated integers preserve ties", False,
         {"y": [1.0, 1.0, 2.0, 2.0, 3.0, 3.0, 4.0, 4.0, 5.0, 5.0],
          "n_permutations": 99, "seed": 1}),
        ("exact binary fractions preserve ties", False,
         {"y": [0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 4.5],
          "n_permutations": 299, "seed": 2}),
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
        scoring="neg_mean_squared_error",
        cv=5,
        n_permutations=p["n_permutations"],
        random_state=p["seed"],
    )
    return float(pvalue)


def expected(p):
    # Documented rule: the p-value is
    #   (1 + #{permuted scores >= observed score}) / (1 + n_permutations).
    # The prediction is always zero and each of the five folds contains two
    # samples. A fold score is therefore -(y_i**2 + y_j**2)/2, and averaging
    # the folds gives -sum(y_i**2)/10 regardless of their order. Consequently
    # all n_permutations scores are mathematical ties.
    n = p["n_permutations"]
    ties = n
    return (1.0 + ties) / (1.0 + n)
