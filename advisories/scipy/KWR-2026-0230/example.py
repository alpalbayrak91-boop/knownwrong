from scipy.stats import fisher_exact

table = [[345, 455], [260, 345]]
_, pvalue = fisher_exact(table, alternative="two-sided")
print(round(float(pvalue), 6))
