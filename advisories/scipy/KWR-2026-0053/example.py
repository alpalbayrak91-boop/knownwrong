from scipy.stats import hypergeom

M, n, N = 390_000, 370_000, 12_000
print(round(float(hypergeom.mean(M, n, N)), 4))
