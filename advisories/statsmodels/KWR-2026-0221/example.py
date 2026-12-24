import numpy as np
import statsmodels.api as sm

x = np.linspace(-1.0, 1.0, 60)
y = np.tile([0, 1, 2, 3, 5, 8], 10)
X = sm.add_constant(x)
res = sm.NegativeBinomial(y, X).fit(use_t=True, disp=0)
print(res.use_t, round(float((res.conf_int()[1, 1] - res.params[1]) / res.bse[1]), 6))
