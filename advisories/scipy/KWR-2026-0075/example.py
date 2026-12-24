import numpy as np
from scipy.stats import mstats

temp = np.ma.masked_array([1.0, 2.0, 3.0, 4.0, 5.0], mask=[0, 1, 0, 0, 0])
yield_kg = np.ma.masked_array([9.0, 8.0, 7.0, 6.0, 5.0], mask=[0, 0, 1, 0, 0])
r, p = mstats.pearsonr(temp, yield_kg)
print(f"r={r:.6f}, p={p:.6f}")
