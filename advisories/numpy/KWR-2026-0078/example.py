import numpy as np

weights = np.arange(24, dtype=np.float64).reshape(4, 2, 3)
inputs = np.arange(60, dtype=np.float64).reshape(4, 3, 5)
out = np.matmul(weights, inputs, order="F")
print(out[0])
