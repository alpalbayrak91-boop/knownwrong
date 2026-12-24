from scipy.stats import binom

n = 10_000
p = 4e-5
q = 1e-20
print("binom.isf:", binom.isf(q, n, p))
