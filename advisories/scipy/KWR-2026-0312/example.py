from scipy.stats import nbinom

counts = [0, 5, 0, 5]
log_probs = nbinom.logcdf(counts, n=4.8, p=0.45)
print("logcdf([0, 5, 0, 5]):", [round(float(v), 4) for v in log_probs])
