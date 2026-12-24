import numpy as np
from scipy.signal import lsim

A = np.array([[-1, 0], [0, -1]])
B, C = np.array([[0], [1]]), np.array([[1, 0]])
_, _, xout = lsim((A, B, C, None), U=None, T=[0.0, 0.5, 1.0], X0=[1.0, 1.0])
print(xout)
