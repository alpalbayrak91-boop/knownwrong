import numpy as np
from scipy.linalg import pinvh

L = np.array([[1.0, -1.0, 0.0], [-1.0, 2.0, -1.0], [0.0, -1.0, 1.0]])
P = pinvh(L)
print(round(float(np.max(np.abs(P @ L @ P - P))), 2))
