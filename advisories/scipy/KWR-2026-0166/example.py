from scipy.stats import truncnorm

# Probability that a standard normal truncated to [10, 12] is below 11.
p = truncnorm.cdf(11.0, 10.0, 12.0)
print(f"truncnorm CDF at midpoint = {p:.6f}")
