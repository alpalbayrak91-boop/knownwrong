from scipy.stats import f

# Extreme upper-tail F quantile with dfn=1, dfd=50000 (from SciPy issue #20835).
q = f.ppf(1.0 - 5e-8, 1, 50000)
print(f"{q:.6f}")
