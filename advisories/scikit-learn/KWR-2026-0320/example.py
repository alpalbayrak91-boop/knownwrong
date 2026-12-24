import numpy as np
from sklearn.linear_model import BayesianRidge

X = np.array([[1.0, 0.0, 1.0], [0.0, 1.0, 1.0]])
y = np.array([1.0, 2.0])
reg = BayesianRidge(fit_intercept=False).fit(X, y)
print(np.linalg.matrix_rank(reg.sigma_))
