import numpy as np
from scipy.sparse import dia_matrix

A = dia_matrix(np.array([[1.0, 0.0, 0.0, 0.0], [0.0, 0.0, 0.0, 0.0]]))
print(A.diagonal(0))
