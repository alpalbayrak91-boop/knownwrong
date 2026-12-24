from scipy.stats import pearson3

# yearly peak flow of a river (m3/s), fitted: mean 420, standard deviation 130, skew -0.6
mean, sd, skew = 420.0, 130.0, -0.6
p_low = pearson3.cdf(250.0, skew, loc=mean, scale=sd)
p_high = pearson3.sf(600.0, skew, loc=mean, scale=sd)
print(f"P(peak below 250)  = {p_low:.4f}")
print(f"P(peak above 600)  = {p_high:.4f}")
