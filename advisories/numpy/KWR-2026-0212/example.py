import numpy as np

values = np.array([[0.0, 0.0], [1.0, 1.0]])
weights = np.array([[1.0, 1.0], [1e10, 1e10]])
med = np.quantile(values, 0.5, axis=(0, 1), weights=weights, method="inverted_cdf")
print(med)
