import numpy as np
from scipy.linalg import inv

Z = np.array([[4.0 + 1.0j, 1.0 - 2.0j], [1.0 - 2.0j, 3.0 + 0.5j]])
Z_inv = inv(Z)
print(round(float(np.max(np.abs(Z @ Z_inv - np.eye(2)))), 6))
