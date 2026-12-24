import numpy as np
from sklearn.model_selection import StratifiedGroupKFold

y = np.array([0, 0, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 0, 0, 1, 1])
groups = np.array([1, 1, 2, 2, 3, 3, 3, 4, 5, 5, 5, 5, 6, 6, 7, 7, 8, 8])
X = np.ones((len(y), 2))
cv = StratifiedGroupKFold(n_splits=3, shuffle=True, random_state=42)
print([round(float(y[test].mean()), 3) for _, test in cv.split(X, y, groups)])
