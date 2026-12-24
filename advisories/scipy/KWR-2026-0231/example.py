import numpy as np
from scipy.stats import zipf

k = np.array([11], dtype=np.int32)
print(float(zipf.pmf(k, np.int32(9))[0]))
