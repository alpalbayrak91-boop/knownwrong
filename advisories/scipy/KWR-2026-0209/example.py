import numpy as np
from scipy.linalg import eigh

h = np.array([[4.0, 1.0], [1.0, 3.0]])
s = np.array([[2.0, 0.3], [0.3, 1.5]])
w, v = eigh(h, s, type=2)
print(round(float(np.max(np.abs(h @ s @ v - v * w))), 6))
