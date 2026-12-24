import numpy as np
from statsmodels.regression.mixed_linear_model import MixedLM

subj = np.repeat(np.arange(6), 2)
grp = (subj % 2).astype(float)
cond = np.tile([0.0, 1.0], 6)
X = np.column_stack([np.ones(12), grp, cond])
y = 10.0 + 5.0 * grp + 2.0 * cond + 0.1 * np.arange(12)
model = MixedLM(y, X, groups=subj)
fe, _ = model.get_fe_params(np.array([[0.0]]), np.array([]))
print([round(float(v), 4) for v in fe])
