import numpy as np
from scipy.stats import Covariance, multivariate_normal

cov = Covariance.from_eigendecomposition((np.array([4.0, 0.0]), np.eye(2)))
draws = multivariate_normal.rvs(mean=[0.0, 10.0], cov=cov, size=5, random_state=0)
print("second coordinate (should all be 10.0):", np.round(draws[:, 1], 4))
