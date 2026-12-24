import numpy as np
import statsmodels.api as sm

y = np.array([3, 5, 7, 9, 4, 8], dtype=float)
x = np.array([0.0, 1.0, 0.5, 1.5, 0.2, 0.8])
exposure = np.array([2, 4, 6, 8, 3, 5], dtype=float)
X = sm.add_constant(x)
res = sm.GLM(y, X, exposure=exposure, family=sm.families.Poisson()).fit()
print(round(float(res.llnull), 6))
