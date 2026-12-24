import numpy as np
from scipy.linalg import solve_continuous_are

A = np.array([[3.0, -3.0], [-1.0, -1.0]])
B, Q, R = np.array([[3.0], [-2.0]]), np.eye(2), np.eye(1)
E = np.array([[1.0, -2.0], [0.0, 100.0]])
X = solve_continuous_are(A, B, Q, R, e=E)
res = A.T @ X @ E + E.T @ X @ A - E.T @ X @ B @ B.T @ X @ E + Q
print(round(float(np.max(np.abs(res))), 4))
