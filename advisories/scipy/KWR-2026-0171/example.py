import numpy as np
from scipy.stats import levene

rng = np.random.default_rng(3)
old_batch = rng.normal(50.0, 2.0, 20).round(1)      # assay results, 20 per batch
new_batch = rng.normal(50.0, 3.2, 20).round(1)
w, p = levene(old_batch, new_batch, center="trimmed", proportiontocut=0.1)
print(f"W = {w:.3f}, p = {p:.4f}")
