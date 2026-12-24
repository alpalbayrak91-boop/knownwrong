from scipy.stats import truncnorm

lower = [-3.0, -2.0]
upper = [3.0, 2.0]

variances = truncnorm.var(lower, upper)
print("variances =", [round(float(v), 4) for v in variances])
