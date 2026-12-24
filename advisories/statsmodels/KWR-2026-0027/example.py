import numpy as np
from statsmodels.stats.meta_analysis import combine_effects

effects = np.array([0.25, 0.30, 0.45, 0.60, 1.20])
variances = np.array([0.03, 0.05, 0.04, 0.03, 0.05])
res = combine_effects(effects, variances, method_re="pm", tau2_start=0.11)
print(res.tau2)
