import numpy as np
from scipy.linalg import bandwidth

stiffness = np.array([
    [2.0, -1.0, 0.0, 0.0, 0.0],
    [-1.0, 2.0, 0.0, 0.0, 0.0],
    [0.0, 0.0, 2.0, -1.0, 0.5],
    [0.0, 0.0, -1.0, 2.0, -1.0],
    [0.0, 0.0, 0.5, -1.0, 2.0],
])
print(bandwidth(stiffness))
