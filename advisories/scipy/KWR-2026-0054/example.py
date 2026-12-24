import numpy as np
from scipy.linalg import solve_discrete_lyapunov

A = np.diag([-0.3] * 10)
A[:2, :2] = [[0.2, 0.6], [-0.6, 0.2]]
Q = np.eye(10, dtype=np.complex128)
X = solve_discrete_lyapunov(A, Q)
print(round(float(np.max(np.abs(A @ X @ A.conj().T - X + Q))), 4))
