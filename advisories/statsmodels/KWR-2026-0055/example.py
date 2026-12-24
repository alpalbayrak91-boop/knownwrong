import numpy as np
from statsmodels.tsa.ardl import ARDL, UECM

y = np.array([10.0, 10.8, 10.3, 11.4, 10.6, 11.1, 12.0, 11.2, 10.5, 11.7, 12.4, 11.0]).reshape(-1, 1)
x = np.array([5.0, 4.6, 5.7, 5.2, 6.1, 5.4, 4.9, 6.3, 5.8, 6.7, 5.1, 5.9]).reshape(-1, 1)
res = UECM.from_ardl(ARDL(y, 1, x, 1)).fit()
print("resid[0]:", round(float(res.resid[0]), 6), "sigma2:", round(float(res.sigma2), 6))
