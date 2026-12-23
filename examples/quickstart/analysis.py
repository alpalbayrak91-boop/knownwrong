"""A small analysis with old pinned versions. Nothing here raises or warns, and one of the numbers is wrong."""
from scipy import stats

skew = -0.8
p = stats.pearson3.sf(1.2, skew)       # chance of exceeding 1.2 under a left-skewed distribution
print(f"p = {p:.4f}")
