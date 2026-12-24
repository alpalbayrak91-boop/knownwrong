import numpy as np
from statsmodels.tools.eval_measures import bias, mse

a16 = np.array([1000, 2000, 3000], dtype=np.int16)
b16 = np.array([1000, 1000, 1000], dtype=np.int16)
print("mse int16:", mse(a16, b16), "expected:", mse(a16.astype(float), b16.astype(float)))

a8 = np.array([1, 2, 3], dtype=np.uint8)
b8 = np.array([3, 2, 1], dtype=np.uint8)
print("bias uint8:", bias(a8, b8), "expected:", bias(a8.astype(float), b8.astype(float)))
