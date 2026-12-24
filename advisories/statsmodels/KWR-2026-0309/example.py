import math
import numpy as np
from statsmodels.tsa.vector_ar.vecm import VECM, coint_johansen

rows = [[math.sin(1.1 * t) + 0.3 * t, math.cos(0.9 * t) + 0.3 * t] for t in range(45)]
data = np.asarray(rows, dtype=float)
cj = coint_johansen(data, det_order=0, k_ar_diff=0)
llf0 = VECM(data, k_ar_diff=0, coint_rank=0, deterministic="co").fit().llf
llf2 = VECM(data, k_ar_diff=0, coint_rank=2, deterministic="co").fit().llf
print("coint_johansen lr1[0]:", round(float(cj.lr1[0]), 4), "VECM LR:", round(float(2 * (llf2 - llf0)), 4))
