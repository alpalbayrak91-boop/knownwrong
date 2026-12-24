import numpy as np
from sklearn.utils.extmath import randomized_svd

X = np.array([[1 + 1j, 2 + 0j], [0 + 1j, 1 - 1j], [2 + 0j, 0 + 2j], [1 - 1j, 1 + 1j]])
_, s, _ = randomized_svd(X, n_components=2, random_state=0)
print(s)
