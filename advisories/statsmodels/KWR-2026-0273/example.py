import numpy as np
from statsmodels.nonparametric.smoothers_lowess import lowess

x = np.arange(20, dtype=float)
y = np.array([0.0] * 10 + [1.0] * 10)
smoothed = lowess(y, x, it=2, return_sorted=False)
print([round(float(v), 4) for v in smoothed[8:12]])
