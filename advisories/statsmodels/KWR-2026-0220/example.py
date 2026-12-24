import numpy as np
import statsmodels.api as sm

counts = [[40, 30, 20], [20, 50, 30], [30, 10, 60]]
y = [o for g, cell in enumerate(counts) for o, n in enumerate(cell) for _ in range(n)]
x = [[1.0, float(g == 1), float(g == 2)] for g, cell in enumerate(counts) for n in cell for _ in range(n)]
res = sm.MNLogit(np.array(y), np.array(x)).fit(disp=0)
wt = res.wald_test([[0, 1, 0, 0, 0, 0]], use_f=False, scalar=True)
print(round(float(wt.statistic), 6))
