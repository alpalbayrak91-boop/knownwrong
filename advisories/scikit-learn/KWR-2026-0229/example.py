import numpy as np
from sklearn.dummy import DummyRegressor
from sklearn.model_selection import permutation_test_score

y = [0.5, 1.0, 0.7, 0.6, 1.3, 0.7, 0.3, 0.2, 1.0, 0.3]
X = np.arange(len(y)).reshape(-1, 1)
_, _, pvalue = permutation_test_score(
    DummyRegressor(strategy="constant", constant=0.0),
    X, y, scoring="neg_mean_squared_error", cv=5, n_permutations=199, random_state=0,
)
print(pvalue)
