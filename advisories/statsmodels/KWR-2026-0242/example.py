import numpy as np
from statsmodels.stats.meta_analysis import effectsize_2proportions

a, na = np.array([3.0, 9.0]), np.array([72.0, 45.0])
c, nc = np.array([0.0, 1.0]), np.array([68.0, 15.0])
eff, var = effectsize_2proportions(a, na, c, nc, statistic="odds-ratio", zero_correction=0.5)
print("eff:", eff)
print("var:", var)
