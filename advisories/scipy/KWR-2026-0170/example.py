import numpy as np
from scipy.linalg import sqrtm

A = np.array([[4.0, 0.0], [1.0j, 9.0]], dtype=np.complex128)
S = sqrtm(A)
print(round(float(np.max(np.abs(S @ S - A))), 4))
