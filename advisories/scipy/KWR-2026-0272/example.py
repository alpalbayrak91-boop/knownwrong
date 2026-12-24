from scipy.stats import binom

print(int(binom.isf(1e-20, 10000, 4e-5)))
